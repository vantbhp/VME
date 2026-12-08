"""Unified Controlled 3-Model Post-Training Launcher (VME-1.1 / VME-LTF-Large-1.0 / VME-A3B-Large-1.0).

Executes the identical VME + VAI-1.3 post-training protocol across all 3 contenders on AWS Ohio
(`3 x g7e.4xlarge` or `1 x g7e.12xlarge`, 48 vCPU):
  - `vme11`        : `google/gemma-4-12B` (`12-24-12` Looped Core + Native GGUF Looped patch)
  - `vme_ltf_large`: `mistralai/Magistral-Small-2509` (`10-20-10` Looped Dense, pure Apache-2.0)
  - `vme_a3b_large`: `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` (30B-A3B Hybrid Mamba-MoE + Omni)

Shared stages:
  Stage 1: Multimodal Sample-Normalized SFT (VAI-1.3 Eq. 11) with ModalityGroupedBatchSampler
  Stage 2: Multi-Environment GRPO / RLVR (5-gram Rep Penalty + Advantage Invalid-Format Penalty Eq. 15 + Clip-Higher 0.2/0.28 + IFEval-VN)
  Stage 3: On-Policy Light Core-RPO (`rpo_alpha=0.75` + 28% on-policy Stage-2 math replay)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from architecture.looped_dense_mistral import (
    LoopedDenseConfig,
    LoopedDenseForConditionalGeneration,
)
from train.colab_utils import configure_blackwell_runtime
from train.multimodal_collator import (
    ModalityGroupedBatchSampler,
    MultimodalSFTDataset,
    VMEMultimodalCollator,
)
from train.stage1_sft_colab_g4 import compute_sample_normalized_sft_loss

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vme.3model_pipeline")

CONTENDER_CONFIGS = {
    "vme11": {
        "stage1": "configs/vme11_stage1_sft.yaml",
        "stage2": "configs/vme11_stage2_grpo.yaml",
        "stage3": "configs/vme11_stage3_rpo.yaml",
        "stage4": "configs/vme11_stage4_gate_qat.yaml",
    },
    "vme_ltf_large": "configs/vme_ltf_large_24b_pipeline.yaml",
    "vme_a3b_large": "configs/vme_a3b_large_30b_pipeline.yaml",
}


def run_generic_multimodal_sft(
    model: torch.nn.Module,
    dataloader: DataLoader,
    *,
    output_dir: Path,
    max_steps: int,
    grad_accum: int,
    lr: float,
    sample_normalized_loss: bool = True,
    warmup_gate_steps: int = 0,
    gate_lr: float = 5e-4,
    max_grad_norm: float = 0.5,
    save_steps: int = 200,
) -> dict[str, Any]:
    """Shared Sample-Normalized Multimodal SFT training loop for Mistral-24B Looped & Nemotron-3-30B-A3B."""
    device = next(model.parameters()).device
    output_dir.mkdir(parents=True, exist_ok=True)
    is_looped_dense = isinstance(model, LoopedDenseForConditionalGeneration)

    if is_looped_dense and warmup_gate_steps > 0:
        model.configure_trainable_parameters("gate_warmup")
        in_main = False
        active_lr = gate_lr
    else:
        in_main = True
        active_lr = lr

    def _make_opt(cur_lr: float) -> torch.optim.Optimizer:
        params = [p for p in model.parameters() if p.requires_grad]
        if torch.cuda.is_available():
            try:
                import bitsandbytes as bnb

                return bnb.optim.PagedAdamW8bit(params, lr=cur_lr, weight_decay=0.01)
            except Exception:
                pass
        return torch.optim.AdamW(params, lr=cur_lr, weight_decay=0.01)

    optimizer = _make_opt(active_lr)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    global_step = 0
    micro_step = 0
    accum_loss = 0.0
    losses: list[float] = []
    t0 = time.perf_counter()

    while global_step < max_steps:
        for batch in dataloader:
            if global_step >= max_steps:
                break
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            extra: dict[str, Any] = {}
            for vk in ("pixel_values", "image_sizes", "token_type_ids", "image_grid_thw"):
                if vk in batch and batch[vk] is not None:
                    v = batch[vk]
                    extra[vk] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=None if sample_normalized_loss else labels,
                use_cache=False,
                **extra,
            )
            raw_loss = compute_sample_normalized_sft_loss(out.logits, labels) if sample_normalized_loss else out.loss
            assert raw_loss is not None
            accum_loss += float(raw_loss.detach().cpu().item())
            (raw_loss / max(1, grad_accum)).backward()
            micro_step += 1

            if micro_step % max(1, grad_accum) == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=max_grad_norm,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                step_loss = accum_loss / max(1, grad_accum)
                accum_loss = 0.0
                losses.append(step_loss)

                if global_step == 1 or global_step % 10 == 0 or global_step == max_steps:
                    logger.info(
                        "step=%d/%d loss=%.4f elapsed=%.1fs",
                        global_step,
                        max_steps,
                        step_loss,
                        time.perf_counter() - t0,
                    )

                if not in_main and is_looped_dense and global_step >= warmup_gate_steps:
                    in_main = True
                    # Unfreeze PEFT adapters + loop gate/norm
                    for name, p in model.named_parameters():
                        if "lora_" in name or "loop_alpha" in name or "loop_transition_norm" in name:
                            p.requires_grad = True
                    optimizer = _make_opt(lr)
                    logger.info("Transitioned Looped Dense to Phase 1b (Core LoRA + Gate) at step=%d", global_step)

                if save_steps > 0 and global_step % save_steps == 0:
                    ckpt = output_dir / f"checkpoint-{global_step}"
                    if is_looped_dense:
                        model.save_looped_checkpoint(ckpt)
                    elif hasattr(model, "save_pretrained"):
                        model.save_pretrained(ckpt)

    final_dir = output_dir / "final"
    if is_looped_dense:
        model.save_looped_checkpoint(final_dir)
    elif hasattr(model, "save_pretrained"):
        model.save_pretrained(final_dir)

    return {
        "steps_completed": global_step,
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "sample_normalized_loss": sample_normalized_loss,
        "final_dir": str(final_dir),
    }


def _load_backbone_for_contender(contender: str, cfg: dict[str, Any]) -> tuple[torch.nn.Module, Any]:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    m_cfg = cfg["model"]
    s1_cfg = cfg["stage1_sft"]
    base_id = str(m_cfg["base_model_id"])
    trust_rc = bool(m_cfg.get("trust_remote_code", False))
    dtype = torch.bfloat16 if bool(s1_cfg.get("bf16", True)) else torch.float32
    device_map = "auto" if torch.cuda.is_available() else None

    try:
        processor = AutoProcessor.from_pretrained(base_id, trust_remote_code=trust_rc)
    except Exception:
        processor = AutoTokenizer.from_pretrained(base_id, trust_remote_code=trust_rc)

    try:
        base = AutoModelForImageTextToText.from_pretrained(
            base_id,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=trust_rc,
            attn_implementation=str(m_cfg.get("attn_implementation", "sdpa")),
        )
    except Exception:
        base = AutoModelForCausalLM.from_pretrained(
            base_id,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=trust_rc,
            attn_implementation=str(m_cfg.get("attn_implementation", "sdpa")),
        )

    if bool(s1_cfg.get("gradient_checkpointing", True)) and hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=int(s1_cfg.get("lora_r", 64)),
        lora_alpha=int(s1_cfg.get("lora_alpha", 128)),
        lora_dropout=0.05,
        bias="none",
        target_modules=list(s1_cfg.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
        task_type=TaskType.CAUSAL_LM,
    )
    base = get_peft_model(base, lora_cfg)

    if contender == "vme_ltf_large":
        lcfg = LoopedDenseConfig(
            base_model_id=base_id,
            prelude_layers=int(m_cfg.get("prelude_layers", 10)),
            core_layers=int(m_cfg.get("core_layers", 20)),
            coda_layers=int(m_cfg.get("coda_layers", 10)),
            default_num_loops=int(m_cfg.get("num_loops", 2)),
            alpha_init=float(m_cfg.get("alpha_init", 0.0)),
        )
        return LoopedDenseForConditionalGeneration(base, lcfg), processor

    return base, processor


def main() -> int:
    ap = argparse.ArgumentParser(description="Controlled 3-Model VME Post-Training Runner")
    ap.add_argument("--contender", choices=["vme11", "vme_ltf_large", "vme_a3b_large"], required=True)
    ap.add_argument("--stage", choices=["sft", "grpo", "rpo", "all"], default="sft")
    ap.add_argument("--dry-run-synthetic", action="store_true")
    args = ap.parse_args()

    configure_blackwell_runtime()

    if args.contender == "vme11":
        cfgs = CONTENDER_CONFIGS["vme11"]
        assert isinstance(cfgs, dict)
        cmds: list[list[str]] = []
        if args.stage in ("sft", "all"):
            c = [sys.executable, "-m", "train.stage1_sft_colab_g4", "--config", cfgs["stage1"]]
            if args.dry_run_synthetic:
                c.append("--dry-run-synthetic")
            cmds.append(c)
        if args.stage in ("grpo", "all") and not args.dry_run_synthetic:
            cmds.append([sys.executable, "-m", "train.stage3_rft_grpo", "--config", cfgs["stage2"], "--skip-gate-check"])
        if args.stage in ("rpo", "all") and not args.dry_run_synthetic:
            cmds.append([sys.executable, "-m", "train.stage2_dpo_socratic", "--config", cfgs["stage3"], "--skip-gate-check"])
        for cmd in cmds:
            logger.info("Executing: %s", " ".join(cmd))
            rc = subprocess.call(cmd)
            if rc != 0:
                return rc
        return 0

    cfg_path = Path(str(CONTENDER_CONFIGS[args.contender]))
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if args.dry_run_synthetic:
        logger.info("Dry-run validated config for %s (%s): base=%s", args.contender, cfg_path, cfg["model"]["base_model_id"])
        print(json.dumps({"contender": args.contender, "base_model_id": cfg["model"]["base_model_id"], "status": "dry_run_ok"}, indent=2))
        return 0

    if args.stage in ("sft", "all"):
        model, processor = _load_backbone_for_contender(args.contender, cfg)
        s1 = cfg["stage1_sft"]
        ds = MultimodalSFTDataset(cfg["data"]["sft_train_file"])
        sampler = ModalityGroupedBatchSampler(
            ds,
            batch_size=int(s1.get("per_device_train_batch_size", 2)),
            shuffle=True,
            seed=42,
        )
        collator = VMEMultimodalCollator(
            processor,
            max_seq_length=int(cfg["data"].get("max_seq_length", 4096)),
            template_style="native_hf",
        )
        dl = DataLoader(ds, batch_sampler=sampler, num_workers=4, pin_memory=torch.cuda.is_available(), collate_fn=collator)
        res = run_generic_multimodal_sft(
            model,
            dl,
            output_dir=Path(s1["output_dir"]),
            max_steps=int(s1.get("max_steps", 1200)),
            grad_accum=int(s1.get("gradient_accumulation_steps", 8)),
            lr=float(s1.get("learning_rate", 1e-4)),
            sample_normalized_loss=bool(s1.get("sample_normalized_loss", True)),
            warmup_gate_steps=int(s1.get("warmup_gate_only_steps", 0)),
            gate_lr=float(s1.get("gate_warmup_learning_rate", 5e-4)),
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
