"""Stage 2 — DPO Socratic & Anti-Hallucination Training (`VME-1.0-SFT` -> `VME-1.0-DPO`).

Curriculum Level 2 (3K-5K chosen/rejected pairs):
  - Teaches Socratic step-by-step guidance instead of dumping full spoilers.
  - Cuts verbose `<think>` chains by 30-40% without sacrificing accuracy.
  - Enforces strict refusal when History / Geography / GDCD prompts lack SGK RAG context.

Configuration:
  - BF16 LoRA (`r=64`, `lora_alpha=128`) across all 48 layers (Prelude + Core + Coda).
  - `beta=0.1`, `LR=5e-6`, cosine schedule, `save_steps=200`, `save_total_limit=1`.
  - Merges LoRA adapters cleanly into `VME-1.0-DPO` while preserving `loop_alpha` & `loop_transition_norm`.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from architecture.modeling_vme_loop import VME1LoopForConditionalGeneration
from architecture.prompt_format import VME11_END_TURN, format_gemma4_native_prompt
from data_factory.sovereignty_guardrail import is_grounded_social_subject, validate_text
from train.colab_utils import (
    ColabCheckpointSyncManager,
    ColabKeepAliveAndTunnel,
    ColabPersistenceConfig,
    configure_blackwell_runtime,
    enforce_previous_stage_gate,
    load_yaml_config,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vme.stage2_dpo")


def compute_sequence_logps(
    logits: torch.Tensor,
    labels: torch.LongTensor,
) -> torch.Tensor:
    """Compute summed token log-probabilities over non-masked (`label != -100`) positions."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    loss_mask = shift_labels != -100
    safe_labels = shift_labels.clamp_min(0)
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    per_token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (per_token_logps * loss_mask.float()).sum(dim=-1)


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    *,
    beta: float = 0.1,
    nll_weight: float = 0.0,
    chosen_token_counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Standard sigmoid DPO loss with optional RPO NLL anchor to prevent likelihood displacement."""
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = beta * (pi_logratios - ref_logratios)
    dpo_loss = -F.logsigmoid(logits).mean()

    nll_loss_val = 0.0
    loss = dpo_loss
    if nll_weight > 0.0:
        if chosen_token_counts is not None:
            denom = chosen_token_counts.to(policy_chosen_logps.dtype).clamp_min(1.0)
            nll = (-policy_chosen_logps / denom).mean()
        else:
            nll = (-policy_chosen_logps / 128.0).mean()
        loss = dpo_loss + float(nll_weight) * nll
        nll_loss_val = float(nll.detach().cpu().item())

    chosen_rewards = (beta * (policy_chosen_logps - ref_chosen_logps)).detach()
    rejected_rewards = (beta * (policy_rejected_logps - ref_rejected_logps)).detach()
    reward_margin = float((chosen_rewards - rejected_rewards).mean().cpu().item())
    reward_acc = float((chosen_rewards > rejected_rewards).float().mean().cpu().item())

    return loss, {
        "dpo_loss": float(dpo_loss.detach().cpu().item()),
        "nll_loss": nll_loss_val,
        "reward_margin": reward_margin,
        "reward_accuracy": reward_acc,
    }


def validate_dpo_pairs_jsonl(jsonl_path: str | Path) -> dict[str, Any]:
    """Validate DPO chosen/rejected pairs for Sovereignty, CJK cleanliness & RAG refusal discipline."""
    total = 0
    invalid = 0
    rag_refusal_pairs = 0
    issues: list[dict[str, Any]] = []

    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            if not raw.strip():
                continue
            total += 1
            rec = json.loads(raw)
            prompt = str(rec.get("prompt", ""))
            chosen = str(rec.get("chosen", ""))
            subject = rec.get("subject")
            rag_context = rec.get("rag_context", "")

            missing_rag_social = is_grounded_social_subject(subject) and not str(rag_context).strip()
            if missing_rag_social:
                rag_refusal_pairs += 1

            g_res = validate_text(
                chosen,
                prompt=prompt,
                subject=subject,
                rag_context=rag_context,
                require_rag_for_social=True,
                require_refusal_when_no_rag=missing_rag_social,
            )
            if not g_res.passed:
                invalid += 1
                issues.append(
                    {
                        "line": line_no,
                        "id": rec.get("id", f"line-{line_no}"),
                        "violations": [v.code for v in g_res.violations],
                    }
                )

    return {
        "total_pairs": total,
        "invalid_pairs": invalid,
        "rag_refusal_pairs": rag_refusal_pairs,
        "passed": invalid == 0,
        "issues_preview": issues[:20],
    }


class DPOPairDataset(Dataset):
    """Tokenizes `(prompt, chosen, rejected)` triplets with prompt tokens masked to -100.

    Supports VME-1.1 Gemma-4 Native `<start_of_turn>`/`<end_of_turn>` + StruQ `<untrusted_rag_context>`
    as well as optional on-policy Stage-2 math replay pair injection (`on_policy_replay_file`).
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: Any,
        max_length: int = 4096,
        *,
        use_gemma4_native: bool = False,
        on_policy_replay_file: str | Path | None = None,
        on_policy_math_replay_ratio: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.rows: list[dict[str, Any]] = []
        with Path(jsonl_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    self.rows.append(json.loads(line))
        if on_policy_replay_file and Path(on_policy_replay_file).exists() and on_policy_math_replay_ratio > 0.0:
            import random as _rnd

            replay_rows = [
                json.loads(l)
                for l in Path(on_policy_replay_file).read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            target_replay = int(len(self.rows) * on_policy_math_replay_ratio / max(1e-6, 1.0 - on_policy_math_replay_ratio))
            if replay_rows and target_replay > 0:
                rng = _rnd.Random(seed)
                rng.shuffle(replay_rows)
                self.rows.extend(replay_rows[:target_replay])
                rng.shuffle(self.rows)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_gemma4_native = use_gemma4_native

    def __len__(self) -> int:
        return len(self.rows)

    def _encode_pair(
        self,
        prompt: str,
        completion: str,
        *,
        subject: str = "toan",
        rag_context: str = "",
        output_mode: str = "tutor",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.use_gemma4_native:
            mode_clean = "json_rubric" if str(output_mode).lower() == "json_rubric" else "tutor"
            prefix = format_gemma4_native_prompt(
                prompt,
                rag_context=rag_context or None,
                output_mode=mode_clean,  # type: ignore[arg-type]
                add_generation_prompt=True,
                lock_core_policy=True,
            )
            full = f"{prefix}{completion}{VME11_END_TURN}\n"
            p_ids = self.tokenizer(prefix, add_special_tokens=False)["input_ids"]
            enc = self.tokenizer(
                full,
                truncation=True,
                max_length=self.max_length,
                padding=False,
                add_special_tokens=False,
                return_tensors="pt",
            )
        else:
            from data_factory.council_3_teachers import build_system_prompt

            sys_p = build_system_prompt(
                subject,
                mode="direct" if subject in {"lich_su", "dia_ly", "gdcd"} else "think",
                require_json_rubric=False,
                rag_context=rag_context,
            )
            prefix = f"### Hướng dẫn:\n{sys_p}\n\n### Câu hỏi:\n{prompt}\n\n### Trả lời:\n"
            full = prefix + completion + (self.tokenizer.eos_token or "")
            p_ids = self.tokenizer(prefix, add_special_tokens=True)["input_ids"]
            enc = self.tokenizer(
                full,
                truncation=True,
                max_length=self.max_length,
                padding=False,
                return_tensors="pt",
            )
        ids = enc["input_ids"].squeeze(0)
        mask = enc["attention_mask"].squeeze(0)
        labels = ids.clone()
        labels[: min(len(p_ids), len(ids))] = -100
        labels[mask == 0] = -100
        return ids, mask, labels

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        rag_ctx = str(row.get("rag_context", "")).strip()
        subj = str(row.get("subject", "toan"))
        out_mode = str(row.get("output_mode", "tutor"))
        raw_prompt = str(row["prompt"])
        c_ids, c_mask, c_lbl = self._encode_pair(raw_prompt, str(row["chosen"]), subject=subj, rag_context=rag_ctx, output_mode=out_mode)
        r_ids, r_mask, r_lbl = self._encode_pair(raw_prompt, str(row["rejected"]), subject=subj, rag_context=rag_ctx, output_mode=out_mode)
        return {
            "chosen_input_ids": c_ids,
            "chosen_attention_mask": c_mask,
            "chosen_labels": c_lbl,
            "rejected_input_ids": r_ids,
            "rejected_attention_mask": r_mask,
            "rejected_labels": r_lbl,
        }


def make_dpo_collate_fn(pad_token_id: int, pad_to_multiple_of: int = 8):
    """Dynamic Tensor-Core-aligned padding collator for DPO chosen/rejected batches."""

    def _pad_stack(tensors: list[torch.Tensor], pad_val: int) -> torch.Tensor:
        max_len = max(t.size(0) for t in tensors)
        if pad_to_multiple_of > 1:
            rem = max_len % pad_to_multiple_of
            if rem != 0:
                max_len += pad_to_multiple_of - rem
        out = torch.full((len(tensors), max_len), pad_val, dtype=tensors[0].dtype)
        for i, t in enumerate(tensors):
            out[i, : t.size(0)] = t
        return out

    def _collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {
            "chosen_input_ids": _pad_stack([b["chosen_input_ids"] for b in batch], pad_token_id),
            "chosen_attention_mask": _pad_stack([b["chosen_attention_mask"] for b in batch], 0),
            "chosen_labels": _pad_stack([b["chosen_labels"] for b in batch], -100),
            "rejected_input_ids": _pad_stack([b["rejected_input_ids"] for b in batch], pad_token_id),
            "rejected_attention_mask": _pad_stack([b["rejected_attention_mask"] for b in batch], 0),
            "rejected_labels": _pad_stack([b["rejected_labels"] for b in batch], -100),
        }

    return _collate


CORE_ONLY_LORA_REGEX = (
    r".*language_model\.layers\.(1[2-9]|2[0-9]|3[0-5])\..*"
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)


def attach_lora_all_48_layers(
    vme_model: VME1LoopForConditionalGeneration,
    lora_cfg: dict[str, Any],
    *,
    freeze_loop_alpha: bool = False,
) -> VME1LoopForConditionalGeneration:
    """Wrap `vme_model.base_model` with BF16 LoRA (`r=64, alpha=128`).

    When `lora_cfg.get("core_only", False)` is True, restricts LoRA strictly to the
    24 Looped Core layers (layers 12..35), keeping Prelude (0..11), Vision Tower,
    Multimodal Projector, and Coda (36..47) bit-exact frozen to prevent VMMU drift.
    """
    from peft import LoraConfig, TaskType, get_peft_model

    if bool(lora_cfg.get("core_only", False)):
        target_modules: Any = str(lora_cfg.get("target_modules_regex", CORE_ONLY_LORA_REGEX))
    else:
        target_modules = list(
            lora_cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
        )

    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 64)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 128)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        target_modules=target_modules,
        task_type=TaskType.CAUSAL_LM,
    )
    vme_model.base_model = get_peft_model(vme_model.base_model, peft_config)
    vme_model.loop_alpha.requires_grad = not freeze_loop_alpha
    for p in vme_model.loop_transition_norm.parameters():
        p.requires_grad = not freeze_loop_alpha
    return vme_model


def merge_lora_and_save(
    vme_model: VME1LoopForConditionalGeneration,
    merged_dir: str | Path,
) -> Path:
    """Merge PEFT LoRA weights cleanly back into base_model and save VME-1.0-DPO."""
    if hasattr(vme_model.base_model, "merge_and_unload"):
        vme_model.base_model = vme_model.base_model.merge_and_unload()
    return vme_model.save_vme_checkpoint(merged_dir)


def run_dpo_training_loop(
    policy_model: VME1LoopForConditionalGeneration,
    ref_model: VME1LoopForConditionalGeneration | None,
    dataloader: DataLoader,
    cfg: dict[str, Any],
    sync_manager: ColabCheckpointSyncManager | None = None,
) -> dict[str, Any]:
    import math
    import time

    tr_cfg = cfg["training"]
    beta = float(tr_cfg.get("beta", 0.1))
    lr = float(tr_cfg.get("learning_rate", 5e-6))
    grad_accum = int(tr_cfg.get("gradient_accumulation_steps", 1))
    num_epochs = int(tr_cfg.get("num_train_epochs", 1))
    max_steps = int(tr_cfg.get("max_steps", 0))
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 0.5))
    save_steps = int(tr_cfg.get("save_steps", 200))
    logging_steps = int(tr_cfg.get("logging_steps", 5))
    num_loops = int(cfg["model"].get("num_loops", 2))
    output_dir = Path(tr_cfg["output_dir"])
    merged_dir = Path(tr_cfg["merged_model_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    device = next(policy_model.parameters()).device
    if ref_model is not None:
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

    if bool(tr_cfg.get("gradient_checkpointing", False)):
        if hasattr(policy_model.base_model, "gradient_checkpointing_enable"):
            policy_model.base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(policy_model.base_model, "enable_input_require_grads"):
                policy_model.base_model.enable_input_require_grads()

    gate_lr = float(tr_cfg.get("loop_gate_lr", 5.0e-4))
    gate_param_ids = {id(policy_model.loop_alpha)} | {
        id(p) for p in policy_model.loop_transition_norm.parameters()
    }
    backbone_params = [p for p in policy_model.parameters() if p.requires_grad and id(p) not in gate_param_ids]
    gate_params = [p for p in policy_model.parameters() if p.requires_grad and id(p) in gate_param_ids]
    trainable = backbone_params + gate_params
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr, "weight_decay": 0.01})
    if gate_params:
        param_groups.append({"params": gate_params, "lr": gate_lr, "weight_decay": 0.0})

    optim_name = str(tr_cfg.get("optim", "adamw"))
    if optim_name == "paged_adamw_8bit":
        try:
            import bitsandbytes as bnb

            optimizer: torch.optim.Optimizer = bnb.optim.PagedAdamW8bit(param_groups)
        except Exception:
            optimizer = torch.optim.AdamW(param_groups)
    else:
        optimizer = torch.optim.AdamW(param_groups)
    logger.info(
        "Stage 2 DPO optimizer param_groups: backbone=%d (lr=%.2e, wd=0.01), loop_gate=%d (lr=%.2e, wd=0.0)",
        len(backbone_params),
        lr,
        len(gate_params),
        gate_lr,
    )

    total_est_steps = max_steps if max_steps > 0 else max(1, (len(dataloader) * num_epochs) // max(1, grad_accum))
    warmup_steps = max(1, int(total_est_steps * float(tr_cfg.get("warmup_ratio", 0.1))))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_est_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    policy_model.train()

    global_step = 0
    micro_step = 0
    metrics_history: list[dict[str, float]] = []
    optimizer.zero_grad(set_to_none=True)
    t_log = time.perf_counter()
    init_ref_alpha = float(policy_model.loop_alpha.detach().cpu().item())

    for _epoch in range(num_epochs):
        for batch in dataloader:
            if max_steps > 0 and global_step >= max_steps:
                break
            c_ids = batch["chosen_input_ids"].to(device, non_blocking=True)
            c_mask = batch["chosen_attention_mask"].to(device, non_blocking=True)
            c_lbl = batch["chosen_labels"].to(device, non_blocking=True)
            r_ids = batch["rejected_input_ids"].to(device, non_blocking=True)
            r_mask = batch["rejected_attention_mask"].to(device, non_blocking=True)
            r_lbl = batch["rejected_labels"].to(device, non_blocking=True)

            with torch.no_grad():
                if ref_model is not None:
                    ref_c_out = ref_model(input_ids=c_ids, attention_mask=c_mask, use_cache=False, num_loops=num_loops)
                    ref_r_out = ref_model(input_ids=r_ids, attention_mask=r_mask, use_cache=False, num_loops=num_loops)
                else:
                    # Reference-free PEFT disable_adapter() + frozen initial loop_alpha
                    was_training = policy_model.training
                    saved_alpha = policy_model.loop_alpha.detach().clone()
                    policy_model.loop_alpha.data.fill_(init_ref_alpha)
                    policy_model.eval()
                    try:
                        with policy_model.base_model.disable_adapter():
                            ref_c_out = policy_model(input_ids=c_ids, attention_mask=c_mask, use_cache=False, num_loops=num_loops)
                            ref_r_out = policy_model(input_ids=r_ids, attention_mask=r_mask, use_cache=False, num_loops=num_loops)
                    finally:
                        policy_model.loop_alpha.data.copy_(saved_alpha)
                    if was_training:
                        policy_model.train()
                ref_c_logps = compute_sequence_logps(ref_c_out.logits, c_lbl)
                ref_r_logps = compute_sequence_logps(ref_r_out.logits, r_lbl)
                del ref_c_out, ref_r_out

            pol_c_out = policy_model(input_ids=c_ids, attention_mask=c_mask, use_cache=False, num_loops=num_loops)
            pol_c_logps = compute_sequence_logps(pol_c_out.logits, c_lbl)
            del pol_c_out
            pol_r_out = policy_model(input_ids=r_ids, attention_mask=r_mask, use_cache=False, num_loops=num_loops)
            pol_r_logps = compute_sequence_logps(pol_r_out.logits, r_lbl)
            del pol_r_out

            chosen_tok_counts = (c_lbl[:, 1:] != -100).sum(dim=-1)
            loss, step_metrics = compute_dpo_loss(
                pol_c_logps,
                pol_r_logps,
                ref_c_logps,
                ref_r_logps,
                beta=beta,
                nll_weight=float(tr_cfg.get("nll_weight", 0.0)),
                chosen_token_counts=chosen_tok_counts,
            )
            (loss / grad_accum).backward()
            micro_step += 1

            if micro_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                metrics_history.append(step_metrics)

                if logging_steps > 0 and (global_step == 1 or global_step % logging_steps == 0):
                    dt = time.perf_counter() - t_log
                    t_log = time.perf_counter()
                    vram_gb = (
                        torch.cuda.memory_allocated() / (1024**3)
                        if torch.cuda.is_available()
                        else 0.0
                    )
                    logger.info(
                        "step=%d/%d dpo_loss=%.4f margin=%.4f acc=%.3f alpha=%.5f lr=%.2e vram_gb=%.2f sec=%.1f",
                        global_step,
                        total_est_steps,
                        step_metrics["dpo_loss"],
                        step_metrics["reward_margin"],
                        step_metrics["reward_accuracy"],
                        float(policy_model.loop_alpha.detach().cpu().item()),
                        float(scheduler.get_last_lr()[0]),
                        vram_gb,
                        dt,
                    )

                if save_steps > 0 and global_step % save_steps == 0:
                    ckpt_dir = output_dir / f"checkpoint-{global_step}"
                    policy_model.save_vme_checkpoint(ckpt_dir)
                    if sync_manager is not None:
                        sync_manager.sync_checkpoint(ckpt_dir, parent_output_dir=output_dir)
        if max_steps > 0 and global_step >= max_steps:
            break

    if bool(cfg.get("lora", {}).get("merge_on_complete", True)):
        merge_lora_and_save(policy_model, merged_dir)
    else:
        policy_model.save_vme_checkpoint(merged_dir)

    if sync_manager is not None:
        sync_manager.sync_checkpoint(merged_dir)

    return {
        "stage": 2,
        "global_steps_completed": global_step,
        "final_metrics": metrics_history[-1] if metrics_history else {},
        "merged_model_dir": str(merged_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 DPO Socratic & RAG-Refusal Training.")
    parser.add_argument("--config", default="configs/stage2_dpo.yaml")
    parser.add_argument("--gate-report", default="", help="Path to Stage-Gate 1 JSON report.")
    parser.add_argument("--skip-gate-check", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    configure_blackwell_runtime()
    gate_cfg = cfg.get("stage_gate", {})
    enforce_previous_stage_gate(
        args.gate_report,
        expected_previous_stage=int(gate_cfg.get("previous_stage", 1)),
        allow_skip=args.skip_gate_check or not bool(gate_cfg.get("require_previous_gate_pass", True)),
    )

    if bool(cfg["data"].get("enforce_sovereignty_guardrail", True)):
        audit = validate_dpo_pairs_jsonl(cfg["data"]["train_file"])
        if not audit["passed"]:
            raise RuntimeError(f"DPO dataset failed Sovereignty/Refusal audit: {audit['issues_preview']}")

    colab_cfg = cfg.get("colab_persistence", {})
    keepalive = ColabKeepAliveAndTunnel()
    if bool(colab_cfg.get("enable_keepalive", True)):
        keepalive.start_heartbeat()

    try:
        from transformers import AutoTokenizer

        init_ckpt = cfg["model"]["init_checkpoint"]
        tokenizer = AutoTokenizer.from_pretrained(init_ckpt)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        dtype = torch.bfloat16 if cfg["training"].get("bf16", True) else torch.float32
        device_map = "cuda:0" if torch.cuda.is_available() else None
        policy_model = VME1LoopForConditionalGeneration.from_vme_checkpoint(
            init_ckpt, torch_dtype=dtype, device_map=device_map
        )
        use_ref_free = bool(cfg["training"].get("use_reference_free_lora_disable", True)) and bool(
            cfg.get("lora", {}).get("enabled", True)
        )
        ref_model = None if use_ref_free else copy.deepcopy(policy_model)
        if bool(cfg.get("lora", {}).get("enabled", True)):
            policy_model = attach_lora_all_48_layers(
                policy_model,
                cfg["lora"],
                freeze_loop_alpha=bool(cfg["model"].get("freeze_loop_alpha", False)),
            )

        dataset = DPOPairDataset(
            cfg["data"]["train_file"],
            tokenizer=tokenizer,
            max_length=int(cfg["data"].get("max_length", 2048)),
            use_gemma4_native=bool(cfg["data"].get("use_gemma4_native", False)),
            on_policy_replay_file=cfg["data"].get("on_policy_replay_file"),
            on_policy_math_replay_ratio=float(cfg["data"].get("on_policy_math_replay_ratio", 0.0)),
            seed=int(cfg["training"].get("seed", 42)),
        )
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        num_workers = int(cfg["training"].get("dataloader_num_workers", 4))
        dataloader = DataLoader(
            dataset,
            batch_size=int(cfg["training"].get("per_device_train_batch_size", 2)),
            shuffle=True,
            collate_fn=make_dpo_collate_fn(pad_id, pad_to_multiple_of=8),
            num_workers=num_workers if torch.cuda.is_available() else 0,
            pin_memory=torch.cuda.is_available(),
        )
        sync_mgr = ColabCheckpointSyncManager(ColabPersistenceConfig.from_yaml_section(colab_cfg))
        summary = run_dpo_training_loop(policy_model, ref_model, dataloader, cfg, sync_manager=sync_mgr)
        merged_dir = Path(cfg["training"]["merged_model_dir"])
        tokenizer.save_pretrained(merged_dir)
        init_dir = Path(init_ckpt)
        if init_dir.is_dir():
            import shutil

            for fname in (
                "preprocessor_config.json",
                "processor_config.json",
                "image_processor_config.json",
                "chat_template.jinja",
                "chat_template.json",
            ):
                src = init_dir / fname
                dst = merged_dir / fname
                if src.exists() and not dst.exists():
                    shutil.copy2(src, dst)
        print(json.dumps(summary, indent=2))
    finally:
        keepalive.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
