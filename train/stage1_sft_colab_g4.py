"""Stage 1 — SFT Training Script (`VME-1.0-Init` -> `VME-1.0-SFT`) for Colab G4 96GB.

Curriculum Level 1:
  - GDPT 2018 foundational STEM / multimodal chart & figure reading / JSON rubric format.
  - Mix ratio: 75% `<think>` reasoning + 15% concise direct + 10% replay preservation.

Training Schedule on 1x NVIDIA RTX PRO 6000 Blackwell 96GB:
  - Fixed `num_loops = 2`.
  - Phase 1a (`step < warmup_gate_only_steps`, default 200): train ONLY `loop_alpha` + `loop_transition_norm`.
  - Phase 1b (`step >= warmup_gate_only_steps`): unfreeze Full FT of 24 Core layers while keeping
    Prelude (12) & Coda (12) frozen (~50-55GB VRAM), `paged_adamw_8bit`, `use_liger_kernel=True`,
    `gradient_checkpointing=True`, `LR=1.5e-5`, `max_grad_norm=0.5`, cosine scheduler.
  - Colab Persistence: `resume_from_checkpoint=True`, `save_steps=200`, `save_total_limit=1` on `/content`,
    automatic backup to Google Drive & Hugging Face private repo.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from architecture.modeling_vme_loop import (
    SyntheticGemma4Config,
    SyntheticGemma4ForConditionalGeneration,
    VME1LoopConfig,
    VME1LoopForConditionalGeneration,
)
from architecture.prompt_format import (
    VME11_END_TURN,
    format_gemma4_native_prompt,
)
from data_factory.sovereignty_guardrail import validate_jsonl_dataset
from train.colab_utils import (
    ColabCheckpointSyncManager,
    ColabKeepAliveAndTunnel,
    ColabPersistenceConfig,
    configure_blackwell_runtime,
    find_latest_checkpoint,
    load_yaml_config,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vme.stage1_sft")


def compute_sample_normalized_sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Sample-Normalized SFT Loss (VAI-1.3 Eq. 11 / Nemotron 3 Super).

    Normalizes cross-entropy by each conversation's supervised assistant token count |O_c|
    before averaging across the batch, preventing long traces from dominating short ones.
    """
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    bsz, seq_len, vocab = shift_logits.shape
    token_losses = F.cross_entropy(
        shift_logits.view(-1, vocab).float(),
        shift_labels.view(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).view(bsz, seq_len)

    valid_mask = (shift_labels != ignore_index).float()
    per_sample_tokens = valid_mask.sum(dim=-1)
    has_tokens = per_sample_tokens > 0
    if not bool(has_tokens.any().item()):
        return (shift_logits.sum() * 0.0)
    per_sample_loss = (token_losses * valid_mask).sum(dim=-1)[has_tokens] / per_sample_tokens[has_tokens]
    return per_sample_loss.mean()


class SFTJsonlDataset(Dataset):
    """Tokenizes prompt/response pairs from JSONL masking prompt tokens with -100.

    Supports both VME-1.1 Gemma-4 native `<start_of_turn>`/`<end_of_turn>` formatting
    (with StruQ `<untrusted_rag_context>` fencing) and legacy VME-1.0 markdown formatting.
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: Any,
        max_seq_length: int = 4096,
        *,
        use_gemma4_native: bool = False,
    ) -> None:
        self.samples: list[dict[str, Any]] = []
        with Path(jsonl_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    self.samples.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.use_gemma4_native = use_gemma4_native

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.samples[idx]
        prompt = str(rec.get("prompt", rec.get("instruction", "")))
        response = str(rec.get("response", rec.get("output", "")))
        rag_ctx = str(rec.get("rag_context", "")).strip()
        output_mode = "json_rubric" if str(rec.get("output_mode", "tutor")).lower() == "json_rubric" else "tutor"

        if self.use_gemma4_native:
            prefix = format_gemma4_native_prompt(
                prompt,
                system_prompt=rec.get("system_prompt"),
                rag_context=rag_ctx or None,
                output_mode=output_mode,
                add_generation_prompt=True,
                lock_core_policy=True,
            )
            full_text = f"{prefix}{response}{VME11_END_TURN}\n"
        else:
            prefix = (
                f"### Ngữ cảnh SGK:\n{rag_ctx}\n\n### Câu hỏi:\n{prompt}\n\n### Trả lời:\n"
                if rag_ctx
                else f"### Câu hỏi:\n{prompt}\n\n### Trả lời:\n"
            )
            full_text = prefix + response + (self.tokenizer.eos_token or "")

        prefix_ids = self.tokenizer(prefix, add_special_tokens=not self.use_gemma4_native)["input_ids"]
        encoded = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_seq_length,
            padding=False,
            add_special_tokens=not self.use_gemma4_native,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        labels = input_ids.clone()

        # Mask prompt prefix from loss (assistant-only loss masking)
        prompt_len = min(len(prefix_ids), input_ids.numel())
        labels[:prompt_len] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def make_dynamic_pad_collate(pad_token_id: int, pad_to_multiple_of: int = 8):
    """Pad each batch only to its longest sample (aligned to 8 for Blackwell Tensor Cores)."""

    def _collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_len = max(item["input_ids"].numel() for item in batch)
        if pad_to_multiple_of > 1:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        for i, item in enumerate(batch):
            n = item["input_ids"].numel()
            input_ids[i, :n] = item["input_ids"]
            attention_mask[i, :n] = item["attention_mask"]
            labels[i, :n] = item["labels"]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return _collate


def _try_enable_liger_kernel(use_liger: bool) -> bool:
    if not use_liger:
        return False
    try:
        from liger_kernel.transformers import apply_liger_kernel_to_gemma2

        apply_liger_kernel_to_gemma2()
        logger.info("Liger Kernel enabled.")
        return True
    except Exception as exc:
        logger.warning("Liger Kernel unavailable in this environment (%s); continuing with standard PyTorch kernels.", exc)
        return False


def _build_optimizer(
    model: VME1LoopForConditionalGeneration,
    *,
    lr: float,
    weight_decay: float,
    optim_name: str,
) -> torch.optim.Optimizer:
    trainable = [p for p in model.parameters() if p.requires_grad]
    if optim_name == "paged_adamw_8bit" and torch.cuda.is_available():
        try:
            import bitsandbytes as bnb

            return bnb.optim.PagedAdamW8bit(trainable, lr=lr, weight_decay=weight_decay)
        except Exception as exc:
            logger.warning("bitsandbytes paged_adamw_8bit unavailable (%s); falling back to AdamW.", exc)
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    if step < warmup_steps and warmup_steps > 0:
        return float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def run_two_phase_sft_loop(
    model: VME1LoopForConditionalGeneration,
    dataloader: DataLoader,
    cfg: dict[str, Any],
    sync_manager: ColabCheckpointSyncManager | None = None,
) -> dict[str, Any]:
    """Execute Stage 1 SFT with Phase 1a (gate warmup) -> Phase 1b (24-layer Core Full FT)."""
    tr_cfg = cfg["training"]
    warmup_gate_steps = int(tr_cfg.get("warmup_gate_only_steps", 200))
    grad_accum = int(tr_cfg.get("gradient_accumulation_steps", 1))
    num_epochs = int(tr_cfg.get("num_train_epochs", 1))
    max_steps_cfg = int(tr_cfg.get("max_steps", -1))
    save_steps = int(tr_cfg.get("save_steps", 200))
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 0.5))
    core_lr = float(tr_cfg.get("learning_rate", 1.5e-5))
    gate_lr = float(tr_cfg.get("gate_warmup_learning_rate", 5.0e-4))
    weight_decay = float(tr_cfg.get("weight_decay", 0.01))
    optim_name = str(tr_cfg.get("optim", "paged_adamw_8bit"))
    output_dir = Path(tr_cfg["output_dir"])
    final_model_dir = Path(tr_cfg["final_model_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    device = next(model.parameters()).device
    total_optim_steps = (
        max_steps_cfg
        if max_steps_cfg > 0
        else max(1, (len(dataloader) * num_epochs) // max(1, grad_accum))
    )
    cosine_warmup_steps = max(1, int(total_optim_steps * float(tr_cfg.get("warmup_ratio", 0.05))))

    global_step = 0
    # Resume from checkpoint if enabled and present
    if bool(tr_cfg.get("resume_from_checkpoint", True)):
        drive_dir = sync_manager.cfg.drive_backup_dir if sync_manager else None
        latest_ckpt = find_latest_checkpoint(output_dir, drive_dir)
        if latest_ckpt is not None and (latest_ckpt / "trainer_state.json").exists():
            state = json.loads((latest_ckpt / "trainer_state.json").read_text(encoding="utf-8"))
            global_step = int(state.get("global_step", 0))
            if (latest_ckpt / "vme_loop_modules.pt").exists():
                model.load_vme_modules(latest_ckpt)
            logger.info("Resumed Stage 1 SFT from %s at global_step=%d", latest_ckpt, global_step)

    in_core_phase = global_step >= warmup_gate_steps
    active_mode = "stage1_core_full_ft" if in_core_phase else "stage1_gate_warmup"
    param_stats = model.configure_trainable_parameters(active_mode)
    logger.info("Stage 1 initial phase=%s trainable_params=%d", active_mode, param_stats["trainable_params"])

    optimizer = _build_optimizer(
        model,
        lr=core_lr if in_core_phase else gate_lr,
        weight_decay=weight_decay,
        optim_name=optim_name,
    )

    if bool(tr_cfg.get("gradient_checkpointing", False)):
        model.gradient_checkpointing_enable(tr_cfg.get("gradient_checkpointing_kwargs"))

    use_sample_norm_loss = bool(tr_cfg.get("sample_normalized_loss", False))
    model.train()
    losses: list[float] = []
    phase_transitions: list[dict[str, Any]] = []
    logging_steps = max(1, int(tr_cfg.get("logging_steps", 10)))
    micro_step = 0
    step_t0 = time.perf_counter()
    accum_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(num_epochs):
        for batch in dataloader:
            if global_step >= total_optim_steps:
                break

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            extra_vision_kwargs: dict[str, Any] = {}
            for vk in (
                "pixel_values",
                "image_position_ids",
                "pixel_position_ids",
                "mm_token_type_ids",
                "image_sizes",
                "token_type_ids",
                "image_grid_thw",
                "image_flags",
                "pixel_attention_mask",
            ):
                if vk in batch and batch[vk] is not None:
                    v = batch[vk]
                    extra_vision_kwargs[vk] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=None if use_sample_norm_loss else labels,
                use_cache=False,
                num_loops=int(cfg["model"].get("num_loops", 2)),
                **extra_vision_kwargs,
            )
            raw_loss = (
                compute_sample_normalized_sft_loss(out.logits, labels)
                if use_sample_norm_loss
                else out.loss
            )
            assert raw_loss is not None
            accum_loss += float(raw_loss.detach().cpu().item())
            loss = raw_loss / grad_accum
            loss.backward()
            micro_step += 1

            if micro_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=max_grad_norm,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                mean_step_loss = accum_loss / grad_accum
                accum_loss = 0.0
                losses.append(mean_step_loss)

                if global_step % logging_steps == 0 or global_step == 1:
                    elapsed = time.perf_counter() - step_t0
                    step_t0 = time.perf_counter()
                    alpha_val = float(model.loop_alpha.detach().cpu().item())
                    vram_gb = (
                        round(torch.cuda.memory_allocated() / (1024**3), 2)
                        if torch.cuda.is_available()
                        else 0.0
                    )
                    cur_lr = optimizer.param_groups[0]["lr"]
                    logger.info(
                        "step=%d/%d phase=%s loss=%.4f alpha=%.5f tanh(alpha)=%.5f lr=%.2e vram_gb=%.2f sec=%.1f",
                        global_step,
                        total_optim_steps,
                        "core_ft" if in_core_phase else "gate_warmup",
                        mean_step_loss,
                        alpha_val,
                        math.tanh(alpha_val),
                        cur_lr,
                        vram_gb,
                        elapsed,
                    )

                # Update cosine schedule during Core phase
                if in_core_phase:
                    mult = _cosine_lr_multiplier(
                        global_step - warmup_gate_steps,
                        max(1, total_optim_steps - warmup_gate_steps),
                        cosine_warmup_steps,
                    )
                    for pg in optimizer.param_groups:
                        pg["lr"] = core_lr * mult

                # Transition Phase 1a -> Phase 1b cleanly at exact step boundary
                if not in_core_phase and global_step >= warmup_gate_steps:
                    in_core_phase = True
                    stats_core = model.configure_trainable_parameters("stage1_core_full_ft")
                    optimizer = _build_optimizer(
                        model,
                        lr=core_lr,
                        weight_decay=weight_decay,
                        optim_name=optim_name,
                    )
                    transition_info = {
                        "step": global_step,
                        "new_phase": "stage1_core_full_ft",
                        "alpha_value": float(model.loop_alpha.detach().cpu().item()),
                        "trainable_params": stats_core["trainable_params"],
                    }
                    phase_transitions.append(transition_info)
                    logger.info("Transitioned to Phase 1b (24-layer Core Full FT): %s", transition_info)

                if save_steps > 0 and global_step % save_steps == 0:
                    ckpt_dir = output_dir / f"checkpoint-{global_step}"
                    model.save_vme_checkpoint(ckpt_dir)
                    (ckpt_dir / "trainer_state.json").write_text(
                        json.dumps({"global_step": global_step, "epoch": epoch, "last_loss": losses[-1]}, indent=2),
                        encoding="utf-8",
                    )
                    if sync_manager is not None:
                        sync_manager.sync_checkpoint(ckpt_dir, parent_output_dir=output_dir)

        if global_step >= total_optim_steps:
            break

    model.save_vme_checkpoint(final_model_dir)
    if sync_manager is not None:
        sync_manager.sync_checkpoint(final_model_dir)

    return {
        "stage": 1,
        "global_steps_completed": global_step,
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "final_alpha": float(model.loop_alpha.detach().cpu().item()),
        "phase_transitions": phase_transitions,
        "final_model_dir": str(final_model_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 SFT for VME-1.0 on Colab G4 96GB.")
    parser.add_argument("--config", default="configs/stage1_sft.yaml", help="Path to Stage 1 YAML config.")
    parser.add_argument("--base-model-override", default=None, help="Optional local/ramdisk path overriding model.base_model_id.")
    parser.add_argument("--dry-run-synthetic", action="store_true", help="Run fast synthetic smoke test.")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    if args.base_model_override:
        cfg.setdefault("model", {})["base_model_id"] = str(args.base_model_override)
    runtime_info = configure_blackwell_runtime()
    logger.info("Runtime info: %s", runtime_info)

    if args.dry_run_synthetic:
        torch.manual_seed(42)
        syn_cfg = SyntheticGemma4Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_kv_shared_layers=2,
        )
        base = SyntheticGemma4ForConditionalGeneration(syn_cfg)
        loop_cfg = VME1LoopConfig(
            base_model_id="google/gemma-4-12B",
            prelude_layers=2,
            core_layers=4,
            coda_layers=2,
            alpha_init=0.0,
        )
        model = VME1LoopForConditionalGeneration(base, loop_cfg)

        class _SyntheticDataset(Dataset):
            def __len__(self) -> int:
                return 8

            def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
                toks = torch.randint(1, syn_cfg.vocab_size, (16,), dtype=torch.long)
                return {"input_ids": toks, "attention_mask": torch.ones_like(toks), "labels": toks.clone()}

        tmp_cfg = json.loads(json.dumps(cfg))
        tmp_cfg["training"].update(
            {
                "warmup_gate_only_steps": 2,
                "max_steps": 4,
                "gradient_accumulation_steps": 1,
                "save_steps": 2,
                "output_dir": "/tmp/vme_stage1_smoke",
                "final_model_dir": "/tmp/vme_stage1_smoke_final",
                "gradient_checkpointing": False,
                "optim": "adamw_torch",
            }
        )
        dl = DataLoader(_SyntheticDataset(), batch_size=2)
        summary = run_two_phase_sft_loop(model, dl, tmp_cfg, sync_manager=None)
        print(json.dumps(summary, indent=2))
        return 0

    # Real Colab G4 run
    data_cfg = cfg["data"]
    if bool(data_cfg.get("enforce_sovereignty_guardrail", True)):
        audit = validate_jsonl_dataset(data_cfg["train_file"])
        if audit["failed_records_count"] > 0:
            raise RuntimeError(
                f"Training dataset failed Sovereignty Guardrail audit: {audit['violation_counts']}"
            )

    _try_enable_liger_kernel(bool(cfg["training"].get("use_liger_kernel", True)))

    colab_cfg = cfg.get("colab_persistence", {})
    keepalive = ColabKeepAliveAndTunnel(
        tunnel_name=str(colab_cfg.get("tunnel_name", "colab-minitron-foundry")),
        tunnel_hostname=str(colab_cfg.get("tunnel_hostname", "minitron.aisolofounder.dev")),
    )
    if bool(colab_cfg.get("enable_keepalive", True)):
        keepalive.start_heartbeat()
    if bool(colab_cfg.get("enable_cloudflare_tunnel", False)):
        keepalive.ensure_cloudflare_tunnel()

    try:
        from transformers import AutoTokenizer

        m_cfg = cfg["model"]
        loop_cfg = VME1LoopConfig(
            base_model_id=str(m_cfg["base_model_id"]),
            forbid_instruct_base=bool(m_cfg.get("forbid_instruct_base", True)),
            prelude_layers=int(m_cfg.get("prelude_layers", 12)),
            core_layers=int(m_cfg.get("core_layers", 24)),
            coda_layers=int(m_cfg.get("coda_layers", 12)),
            default_num_loops=int(m_cfg.get("num_loops", 2)),
            alpha_init=float(m_cfg.get("alpha_init", 0.0)),
            enforce_shared_kv_boundary=bool(m_cfg.get("enforce_shared_kv_boundary", True)),
        )
        tokenizer = AutoTokenizer.from_pretrained(loop_cfg.base_model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = VME1LoopForConditionalGeneration.from_base_pretrained(
            base_model_id=loop_cfg.base_model_id,
            loop_config=loop_cfg,
            torch_dtype=torch.bfloat16 if cfg["training"].get("bf16", True) else torch.float32,
            attn_implementation=str(m_cfg.get("attn_implementation", "sdpa")),
        )
        if bool(data_cfg.get("vision_enabled", False)):
            from transformers import AutoProcessor
            from train.multimodal_collator import (
                ModalityGroupedBatchSampler,
                MultimodalSFTDataset,
                VMEMultimodalCollator,
            )

            try:
                processor = AutoProcessor.from_pretrained(loop_cfg.base_model_id)
            except Exception:
                processor = tokenizer
            mm_dataset = MultimodalSFTDataset(data_cfg["train_file"])
            sampler = ModalityGroupedBatchSampler(
                mm_dataset,
                batch_size=int(cfg["training"].get("per_device_train_batch_size", 2)),
                shuffle=True,
                seed=int(cfg["training"].get("seed", 42)),
            )
            collator = VMEMultimodalCollator(
                processor,
                max_seq_length=int(data_cfg.get("max_seq_length", 4096)),
                template_style="gemma4_native" if bool(data_cfg.get("use_gemma4_native", True)) else "native_hf",
            )
            dataloader = DataLoader(
                mm_dataset,
                batch_sampler=sampler,
                num_workers=int(cfg["training"].get("dataloader_num_workers", 4)),
                pin_memory=bool(cfg["training"].get("pin_memory", torch.cuda.is_available())),
                collate_fn=collator,
            )
        else:
            dataset = SFTJsonlDataset(
                data_cfg["train_file"],
                tokenizer=tokenizer,
                max_seq_length=int(data_cfg.get("max_seq_length", 4096)),
                use_gemma4_native=bool(data_cfg.get("use_gemma4_native", False)),
            )
            dataloader = DataLoader(
                dataset,
                batch_size=int(cfg["training"].get("per_device_train_batch_size", 2)),
                shuffle=True,
                num_workers=int(cfg["training"].get("dataloader_num_workers", 4)),
                pin_memory=bool(cfg["training"].get("pin_memory", torch.cuda.is_available())),
                collate_fn=make_dynamic_pad_collate(int(tokenizer.pad_token_id or 0)),
            )
        sync_mgr = ColabCheckpointSyncManager(ColabPersistenceConfig.from_yaml_section(colab_cfg))
        summary = run_two_phase_sft_loop(model, dataloader, cfg, sync_manager=sync_mgr)
        tokenizer.save_pretrained(cfg["training"]["final_model_dir"])
        print(json.dumps(summary, indent=2))
    finally:
        keepalive.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
