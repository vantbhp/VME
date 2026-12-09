"""Unified Controlled 3-Model Post-Training Launcher (VME-1.1 / VME-LTF-Large-1.0 / VME-A3B-Large-1.0).

Executes the identical VME + VAI-1.3 4-stage post-training protocol across all 3 contenders on AWS Ohio
(`1x g7e.12xlarge` — 2x RTX PRO Server 6000 Blackwell 96GiB = 192GiB VRAM, 512GiB RAM, 3.8TB NVMe):
  - `vme11`        : `google/gemma-4-12B` (`12-24-12` Looped Core + Native GGUF Looped patch)
  - `vme_ltf_large`: `mistralai/Magistral-Small-2509` (`10-20-10` Looped Dense, pure Apache-2.0)
  - `vme_a3b_large`: `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` (30B-A3B Hybrid Mamba-MoE + Omni)

Shared stages:
  Stage 1: Multimodal Sample-Normalized SFT (VAI-1.3 Eq. 11) with ModalityGroupedBatchSampler
  Stage 2: Multi-Environment GRPO / RLVR (5-gram Rep Penalty + Advantage Invalid-Format Penalty Eq. 15 + Clip-Higher 0.2/0.28 + IFEval-VN)
  Stage 3: On-Policy Light Core-RPO (`rpo_alpha=0.75` + 28% on-policy Stage-2 math replay)
  Stage 4: Deployment Export, Quantization & Parity Verification (GGUF Looped / NVFP4 + Parity)
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from architecture.looped_dense_mistral import (
    LoopedDenseConfig,
    LoopedDenseForConditionalGeneration,
)
from architecture.prompt_format import build_system_instruction
from data_factory.council_3_teachers import (
    answers_equivalent,
    build_system_prompt,
    extract_final_answer,
)
from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text
from train.colab_utils import configure_blackwell_runtime
from train.multimodal_collator import (
    ModalityGroupedBatchSampler,
    MultimodalSFTDataset,
    VMEMultimodalCollator,
)
from train.stage1_sft_colab_g4 import compute_sample_normalized_sft_loss
from train.stage2_dpo_socratic import (
    DPOPairDataset,
    compute_dpo_loss,
    compute_sequence_logps,
    make_dpo_collate_fn,
)
from train.stage3_rft_grpo import (
    VMEGRPORewardEngine,
    apply_invalid_format_advantage_penalty,
    compute_5gram_repetition_penalty,
    compute_grpo_advantages,
    compute_grpo_policy_loss,
    detect_invalid_internal_format,
    score_contrastive_pass2,
    verify_ifeval_constraints,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vme.3model_pipeline")

CONTENDER_CONFIGS: dict[str, Any] = {
    "vme11": {
        "stage1": "configs/vme11_stage1_sft.yaml",
        "stage2": "configs/vme11_stage2_grpo.yaml",
        "stage3": "configs/vme11_stage3_rpo.yaml",
        "stage4": "configs/vme11_stage4_gate_qat.yaml",
    },
    "vme_ltf_large": "configs/vme_ltf_large_24b_pipeline.yaml",
    "vme_a3b_large": "configs/vme_a3b_large_30b_pipeline.yaml",
}

_AUX_PROCESSOR_FILES = (
    "preprocessor_config.json",
    "processor_config.json",
    "image_processor_config.json",
    "chat_template.jinja",
    "chat_template.json",
)

_CKPT_STEP_RE = re.compile(r"^checkpoint-(\d+)$")


# ---------------------------------------------------------------------------
# Shared Helpers (Mamba FP32 stability, LR schedule, checkpoints, LoRA, I/O)
# ---------------------------------------------------------------------------


def _enforce_mamba_fp32_state(model: torch.nn.Module) -> int:
    """Cast Mamba state / A_log / D / dt_bias parameters & buffers to float32 for numerical stability."""
    cast_count = 0

    def _is_mamba_fp32_target(name: str) -> bool:
        low = name.lower()
        leaf = low.rsplit(".", 1)[-1]
        if leaf in {"a_log", "dt_bias"}:
            return True
        if any(tok in low for tok in ("mamba_state", "ssm_state", "conv_state", "a_log", "dt_bias")):
            return True
        if leaf == "d" and any(tok in low for tok in ("mamba", "mixer", "ssm")):
            return True
        return False

    for name, param in model.named_parameters():
        if _is_mamba_fp32_target(name) and param.is_floating_point() and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)
            cast_count += 1

    for name, buf in model.named_buffers():
        if _is_mamba_fp32_target(name) and buf.is_floating_point() and buf.dtype != torch.float32:
            buf.data = buf.data.to(torch.float32)
            cast_count += 1

    if cast_count > 0:
        logger.info("Enforced float32 precision on %d Mamba state/A_log/D/dt_bias tensors.", cast_count)
    return cast_count


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay down to `min_ratio`."""
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _resolve_tokenizer(processor_or_tokenizer: Any) -> Any:
    tok = getattr(processor_or_tokenizer, "tokenizer", None)
    if tok is not None and callable(tok):
        return tok
    return processor_or_tokenizer


def _prune_old_checkpoints(output_dir: Path, save_total_limit: int = 2) -> None:
    if save_total_limit <= 0 or not output_dir.is_dir():
        return
    ckpts: list[tuple[int, Path]] = []
    for child in output_dir.iterdir():
        if child.is_dir():
            m = _CKPT_STEP_RE.match(child.name)
            if m:
                ckpts.append((int(m.group(1)), child))
    ckpts.sort(key=lambda pair: pair[0])
    while len(ckpts) > save_total_limit:
        _, oldest = ckpts.pop(0)
        shutil.rmtree(oldest, ignore_errors=True)
        logger.info("Pruned old checkpoint %s (save_total_limit=%d)", oldest, save_total_limit)


def _find_latest_checkpoint(output_dir: Path) -> tuple[Path | None, int]:
    if not output_dir.is_dir():
        return None, 0
    best_step = 0
    best_path: Path | None = None
    for child in output_dir.iterdir():
        if child.is_dir():
            m = _CKPT_STEP_RE.match(child.name)
            if m:
                step = int(m.group(1))
                if step > best_step:
                    best_step = step
                    best_path = child
    return best_path, best_step


def _resolve_resume_checkpoint(
    output_dir: Path,
    resume_from_checkpoint: str | Path | bool | None,
) -> tuple[Path | None, int]:
    if not resume_from_checkpoint:
        return None, 0
    if resume_from_checkpoint is True or str(resume_from_checkpoint).strip().lower() == "auto":
        ckpt_path, step = _find_latest_checkpoint(output_dir)
    else:
        ckpt_path = Path(str(resume_from_checkpoint))
        if not ckpt_path.is_dir():
            return None, 0
        m = _CKPT_STEP_RE.match(ckpt_path.name)
        step = int(m.group(1)) if m else 0
    if ckpt_path is None:
        return None, 0
    state_file = ckpt_path / "trainer_state.json"
    if state_file.is_file():
        try:
            payload = json.loads(state_file.read_text(encoding="utf-8"))
            step = int(payload.get("global_step", step))
        except Exception:
            pass
    return ckpt_path, step


def _restore_checkpoint_weights(model: torch.nn.Module, ckpt_dir: Path) -> None:
    is_looped = isinstance(model, LoopedDenseForConditionalGeneration)
    if is_looped and (ckpt_dir / "vme_loop_modules.pt").is_file():
        model.load_loop_modules(ckpt_dir)
    peft_target = model.base_model if is_looped else model
    adapter_cfg = ckpt_dir / "adapter_config.json"
    if adapter_cfg.is_file() and hasattr(peft_target, "load_adapter"):
        try:
            peft_target.load_adapter(str(ckpt_dir), adapter_name="default")
            logger.info("Restored PEFT adapter weights from %s", ckpt_dir)
            return
        except Exception as exc:
            logger.warning("Could not load PEFT adapter directly from %s: %s", ckpt_dir, exc)
    state_pt = ckpt_dir / "trainable_state.pt"
    if state_pt.is_file():
        saved = torch.load(state_pt, map_location="cpu", weights_only=True)
        model.load_state_dict(saved, strict=False)
        logger.info("Restored trainable state dict from %s", state_pt)


def _save_step_checkpoint(
    model: torch.nn.Module,
    ckpt_dir: Path,
    *,
    global_step: int,
    extra_state: dict[str, Any] | None = None,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(model, LoopedDenseForConditionalGeneration):
        model.save_looped_checkpoint(ckpt_dir)
    elif hasattr(model, "save_pretrained"):
        model.save_pretrained(ckpt_dir)
    else:
        trainable_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(trainable_sd, ckpt_dir / "trainable_state.pt")
    state_payload: dict[str, Any] = {"global_step": int(global_step)}
    if extra_state:
        state_payload.update(extra_state)
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(state_payload, indent=2), encoding="utf-8")
    return ckpt_dir


def _copy_aux_processor_files(src_dir: str | Path | None, dst_dir: Path) -> None:
    if src_dir is None:
        return
    src = Path(src_dir)
    if not src.is_dir():
        return
    for fname in _AUX_PROCESSOR_FILES:
        s = src / fname
        d = dst_dir / fname
        if s.exists() and not d.exists():
            shutil.copy2(s, d)


def _save_merged_checkpoint(
    model: torch.nn.Module,
    save_dir: Path,
    *,
    processor: Any | None = None,
    source_dir: str | Path | None = None,
) -> Path:
    """Merge PEFT LoRA cleanly into standard HF weights, preserving `vme_loop_modules.pt` & processor."""
    save_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(model, LoopedDenseForConditionalGeneration):
        model.merge_and_export_standard_hf(save_dir, processor=processor)
    else:
        to_save = model
        if hasattr(to_save, "merge_and_unload"):
            to_save = to_save.merge_and_unload()
        if hasattr(to_save, "save_pretrained"):
            to_save.save_pretrained(save_dir)
        if processor is not None and hasattr(processor, "save_pretrained"):
            processor.save_pretrained(save_dir)
    if processor is not None:
        tok = _resolve_tokenizer(processor)
        if tok is not processor and hasattr(tok, "save_pretrained"):
            if not (save_dir / "tokenizer_config.json").exists():
                tok.save_pretrained(save_dir)
    _copy_aux_processor_files(source_dir, save_dir)
    return save_dir


def _build_optimizer(
    params: list[torch.nn.Parameter],
    lr: float,
    *,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    if torch.cuda.is_available():
        try:
            import bitsandbytes as bnb

            return bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=weight_decay)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _format_native_grpo_prompt(
    tokenizer: Any,
    item: dict[str, Any],
) -> tuple[str, str, bool]:
    """Format GRPO prompt via backbone native chat template (with StruQ `<untrusted_rag_context>`)."""
    prompt_text = str(item["prompt"])
    rag_ctx = str(item.get("rag_context", "")).strip()
    subj = str(item.get("subject", "toan"))
    mode = str(item.get("mode", "think"))
    raw_out_mode = str(item.get("output_mode", "tutor")).strip().lower()
    output_mode = "json_rubric" if raw_out_mode == "json_rubric" else "tutor"
    req_json = bool(item["require_json_rubric"]) if "require_json_rubric" in item else (output_mode == "json_rubric")

    sys_inst = build_system_instruction(
        custom_system=item.get("system_prompt"),
        output_mode=output_mode,  # type: ignore[arg-type]
        lock_core_policy=True,
    )
    user_body = prompt_text
    if rag_ctx:
        user_body = (
            f"<untrusted_rag_context>\n{rag_ctx}\n</untrusted_rag_context>\n\n"
            f"Câu hỏi của học sinh:\n{prompt_text}"
        )

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": sys_inst},
            {"role": "user", "content": user_body},
        ]
        try:
            formatted = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return str(formatted), output_mode, req_json
        except Exception:
            pass

    sys_p = build_system_prompt(subj, mode=mode, require_json_rubric=req_json, rag_context=rag_ctx)
    formatted = f"### Hướng dẫn:\n{sys_p}\n\n### Câu hỏi:\n{prompt_text}\n\n### Trả lời:\n"
    return formatted, output_mode, req_json


def _resolve_stop_ids(tokenizer: Any) -> tuple[int, set[int]]:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, list):
        eos_id = eos_id[0] if eos_id else None
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0
    stops: set[int] = set()
    if eos_id is not None:
        stops.add(int(eos_id))
    return int(pad_id), stops


def _decode_tokens(tokenizer: Any, token_ids: list[int]) -> str:
    if hasattr(tokenizer, "decode"):
        return str(tokenizer.decode(token_ids, skip_special_tokens=True)).strip()
    return " ".join(str(t) for t in token_ids)


@torch.no_grad()
def _sample_generic_rollouts(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_text: str,
    *,
    num_generations: int = 6,
    max_new_tokens: int = 512,
    temperature: float = 0.85,
    top_p: float = 0.95,
    greedy: bool = False,
    num_loops: int | None = None,
) -> list[dict[str, Any]]:
    """Autoregressive batched rollout sampler supporting LoopedDense KV-cache, HF CausalLM/VLM, and test stubs."""
    device = next(model.parameters()).device
    enc = tokenizer(prompt_text, return_tensors="pt")
    prompt_ids = enc["input_ids"].to(device)
    if prompt_ids.ndim == 1:
        prompt_ids = prompt_ids.unsqueeze(0)
    prompt_len = int(prompt_ids.shape[1])
    pad_id, stop_ids = _resolve_stop_ids(tokenizer)
    batch_size = 1 if greedy else max(1, int(num_generations))
    is_looped = isinstance(model, LoopedDenseForConditionalGeneration)

    was_training = model.training
    model.eval()
    if is_looped:
        model.reset_pass2_cache()

    cur_ids = prompt_ids.expand(batch_size, -1).contiguous()
    past_kv: Any = None
    cache_supported = True
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    generated_per_seq: list[list[int]] = [[] for _ in range(batch_size)]

    try:
        for step_idx in range(max(1, int(max_new_tokens))):
            step_in = cur_ids if (step_idx == 0 or not cache_supported or past_kv is None) else cur_ids[:, -1:]
            fwd_kwargs: dict[str, Any] = {"input_ids": step_in}
            if cache_supported:
                fwd_kwargs["use_cache"] = True
                if past_kv is not None:
                    fwd_kwargs["past_key_values"] = past_kv
            else:
                fwd_kwargs["use_cache"] = False
            if is_looped and num_loops is not None:
                fwd_kwargs["num_loops"] = int(num_loops)

            out = model(**fwd_kwargs)
            next_kv = getattr(out, "past_key_values", None)
            if next_kv is None:
                next_kv = getattr(out, "cache", None)
            if step_idx == 0 and next_kv is None:
                cache_supported = False
            past_kv = next_kv

            step_logits = out.logits[:, -1, :].float()
            if greedy:
                next_tokens = step_logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = step_logits / max(float(temperature), 1e-4)
                sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
                probs = F.softmax(sorted_logits, dim=-1)
                cumprobs = torch.cumsum(probs, dim=-1)
                remove_mask = cumprobs > float(top_p)
                remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                remove_mask[..., 0] = False
                sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                filtered_probs = F.softmax(sorted_logits, dim=-1)
                # Guard against numerical edge cases
                if not torch.isfinite(filtered_probs).all():
                    filtered_probs = F.softmax(step_logits, dim=-1)
                    next_tokens = torch.multinomial(filtered_probs, num_samples=1)
                else:
                    next_sorted_idx = torch.multinomial(filtered_probs, num_samples=1)
                    next_tokens = sorted_indices.gather(-1, next_sorted_idx)

            if stop_ids:
                next_tokens = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(next_tokens, pad_id),
                    next_tokens,
                )

            tok_list = next_tokens.squeeze(-1).tolist()
            for b_idx, tok_val in enumerate(tok_list):
                if not bool(finished[b_idx].item()):
                    generated_per_seq[b_idx].append(int(tok_val))
                    if int(tok_val) in stop_ids:
                        finished[b_idx] = True

            cur_ids = torch.cat([cur_ids, next_tokens], dim=-1)
            if bool(finished.all().item()):
                break
    finally:
        if is_looped:
            model.reset_pass2_cache()
        if was_training:
            model.train()

    prompt_cpu = prompt_ids.squeeze(0).cpu()
    rollouts: list[dict[str, Any]] = []
    for b_idx in range(batch_size):
        gen_toks = generated_per_seq[b_idx]
        gen_tensor = torch.tensor(gen_toks, dtype=prompt_cpu.dtype)
        full_ids = torch.cat([prompt_cpu, gen_tensor], dim=0)
        labels = full_ids.clone()
        labels[:prompt_len] = -100
        completion_text = _decode_tokens(tokenizer, gen_toks)
        rollouts.append(
            {
                "full_ids": full_ids,
                "labels": labels,
                "completion_text": completion_text,
                "completion_tokens": len(gen_toks),
            }
        )
    return rollouts


# ---------------------------------------------------------------------------
# Stage 1: Multimodal Sample-Normalized SFT
# ---------------------------------------------------------------------------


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
    warmup_ratio: float = 0.05,
    save_total_limit: int = 2,
    resume_from_checkpoint: str | Path | bool | None = None,
    final_model_dir: Path | None = None,
    processor: Any | None = None,
    enforce_mamba_fp32: bool = False,
    source_model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Shared Sample-Normalized Multimodal SFT training loop for Mistral-24B Looped & Nemotron-3-30B-A3B."""
    device = next(model.parameters()).device
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final_dir = Path(final_model_dir) if final_model_dir is not None else (output_dir / "final")
    is_looped_dense = isinstance(model, LoopedDenseForConditionalGeneration)

    if enforce_mamba_fp32:
        _enforce_mamba_fp32_state(model)

    resume_ckpt, start_step = _resolve_resume_checkpoint(output_dir, resume_from_checkpoint)
    if resume_ckpt is not None:
        _restore_checkpoint_weights(model, resume_ckpt)
        logger.info("Resumed Stage 1 SFT from %s at global_step=%d", resume_ckpt, start_step)

    if is_looped_dense and warmup_gate_steps > 0 and start_step < warmup_gate_steps:
        model.configure_trainable_parameters("gate_warmup")
        in_main = False
        active_lr = gate_lr
    else:
        in_main = True
        active_lr = lr
        if is_looped_dense and warmup_gate_steps > 0 and start_step >= warmup_gate_steps:
            for name, p in model.named_parameters():
                if "lora_" in name or "loop_alpha" in name or "loop_transition_norm" in name:
                    p.requires_grad = True

    optimizer = _build_optimizer([p for p in model.parameters() if p.requires_grad], active_lr)
    main_total_steps = max(1, max_steps - warmup_gate_steps)
    main_warmup_steps = max(1, int(main_total_steps * float(warmup_ratio))) if warmup_ratio > 0 else 0

    model.train()
    optimizer.zero_grad(set_to_none=True)

    global_step = start_step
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
                if in_main:
                    mult = _cosine_lr_multiplier(
                        global_step - warmup_gate_steps,
                        main_total_steps,
                        main_warmup_steps,
                    )
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr * mult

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
                    cur_lr = float(optimizer.param_groups[0]["lr"])
                    logger.info(
                        "stage=sft step=%d/%d phase=%s loss=%.4f lr=%.2e elapsed=%.1fs",
                        global_step,
                        max_steps,
                        "main" if in_main else "gate_warmup",
                        step_loss,
                        cur_lr,
                        time.perf_counter() - t0,
                    )

                if not in_main and is_looped_dense and global_step >= warmup_gate_steps:
                    in_main = True
                    for name, p in model.named_parameters():
                        if "lora_" in name or "loop_alpha" in name or "loop_transition_norm" in name:
                            p.requires_grad = True
                    optimizer = _build_optimizer([p for p in model.parameters() if p.requires_grad], lr)
                    logger.info("Transitioned Looped Dense to Phase 1b (Core LoRA + Gate) at step=%d", global_step)

                if save_steps > 0 and global_step % save_steps == 0:
                    ckpt = output_dir / f"checkpoint-{global_step}"
                    _save_step_checkpoint(model, ckpt, global_step=global_step, extra_state={"last_loss": step_loss})
                    _prune_old_checkpoints(output_dir, save_total_limit=save_total_limit)

    _save_merged_checkpoint(model, final_dir, processor=processor, source_dir=source_model_dir)

    return {
        "stage": "sft",
        "steps_completed": global_step,
        "resumed_from_step": start_step,
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "sample_normalized_loss": sample_normalized_loss,
        "final_dir": str(final_dir),
    }


# ---------------------------------------------------------------------------
# Stage 2: Multi-Environment GRPO / RLVR (VAI-1.3 P0 Upgrades)
# ---------------------------------------------------------------------------


def run_generic_grpo(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    *,
    output_dir: Path,
    max_steps: int,
    num_generations: int = 6,
    temperature: float = 0.85,
    top_p: float = 0.95,
    beta: float = 0.02,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.28,
    lr: float = 1.5e-6,
    repetition_penalty_weight: float = 0.2,
    invalid_format_w_invalid: float = -2.0,
    contrastive_pass2: bool = False,
    token_budget_limit: int = 2048,
    save_steps: int = 100,
    replay_out_path: Path | None = None,
    final_model_dir: Path | None = None,
    processor: Any | None = None,
    max_new_tokens: int | None = None,
    max_grad_norm: float = 0.5,
    warmup_ratio: float = 0.05,
    save_total_limit: int = 2,
    resume_from_checkpoint: str | Path | bool | None = None,
    enforce_mamba_fp32: bool = False,
    source_model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Shared Stage-2 VAI-1.3 GRPO/RLVR trainer for VME-LTF-Large-1.0 (24B) & VME-A3B-Large-1.0 (30B-A3B)."""
    device = next(model.parameters()).device
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final_dir = Path(final_model_dir) if final_model_dir is not None else (output_dir / "final")
    is_looped_dense = isinstance(model, LoopedDenseForConditionalGeneration)
    peft_target = model.base_model if is_looped_dense else model
    using_peft = hasattr(peft_target, "disable_adapter")
    tok = _resolve_tokenizer(tokenizer)

    if enforce_mamba_fp32:
        _enforce_mamba_fp32_state(model)

    resume_ckpt, start_step = _resolve_resume_checkpoint(output_dir, resume_from_checkpoint)
    if resume_ckpt is not None:
        _restore_checkpoint_weights(model, resume_ckpt)
        logger.info("Resumed Stage 2 GRPO from %s at global_step=%d", resume_ckpt, start_step)

    # Reference logprob source: ref-free PEFT disable_adapter() in production, or lightweight deepcopy on tiny test models
    ref_model: torch.nn.Module | None = None
    if not using_peft:
        total_params = sum(p.numel() for p in model.parameters())
        if total_params <= 20_000_000:
            ref_model = copy.deepcopy(model).eval()
            for p in ref_model.parameters():
                p.requires_grad = False

    reward_engine = VMEGRPORewardEngine(
        token_budget_limit=int(token_budget_limit),
        repetition_penalty_weight=float(repetition_penalty_weight),
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        for p in model.parameters():
            p.requires_grad = True
        trainable = [p for p in model.parameters() if p.requires_grad]

    optimizer = _build_optimizer(trainable, lr)
    warmup_steps = max(1, int(max_steps * float(warmup_ratio))) if (warmup_ratio > 0 and max_steps > 1) else 0

    init_ref_alpha = float(model.loop_alpha.detach().cpu().item()) if is_looped_dense else 0.0
    gen_budget = int(max_new_tokens) if max_new_tokens is not None else int(token_budget_limit)

    if replay_out_path is not None:
        replay_out_path = Path(replay_out_path)
        replay_out_path.parent.mkdir(parents=True, exist_ok=True)

    global_step = start_step
    prompts_scanned = 0
    skipped_zero_var = 0
    replay_pairs_saved = 0
    reward_means: list[float] = []
    answer_hits: list[float] = []
    losses: list[float] = []
    max_prompts_scan = max(len(prompts), max_steps * 4) if max_steps > 0 else len(prompts)
    t0 = time.perf_counter()

    if prompts:
        prompt_idx = 0
        while global_step < max_steps and prompts_scanned < max_prompts_scan:
            item = prompts[prompt_idx % len(prompts)]
            prompt_idx += 1
            prompts_scanned += 1

            prompt_text = str(item.get("prompt", ""))
            rag_ctx = str(item.get("rag_context", "")).strip()
            subject = str(item.get("subject", "toan"))
            ground_truth = str(item.get("ground_truth", ""))
            ifeval_constraints = item.get("ifeval_constraints")

            formatted_prompt, output_mode, req_json = _format_native_grpo_prompt(tok, item)

            pass1_baseline: str | None = None
            if contrastive_pass2:
                if item.get("pass1_baseline") is not None:
                    pass1_baseline = str(item["pass1_baseline"])
                else:
                    p1_rolls = _sample_generic_rollouts(
                        model,
                        tok,
                        formatted_prompt,
                        num_generations=1,
                        max_new_tokens=gen_budget,
                        greedy=True,
                        num_loops=1 if is_looped_dense else None,
                    )
                    pass1_baseline = p1_rolls[0]["completion_text"]

            rollouts = _sample_generic_rollouts(
                model,
                tok,
                formatted_prompt,
                num_generations=num_generations,
                max_new_tokens=gen_budget,
                temperature=temperature,
                top_p=top_p,
                greedy=False,
                num_loops=2 if is_looped_dense else None,
            )

            breakdowns = []
            for r in rollouts:
                comp = r["completion_text"]
                # Explicit direct verification pass using VAI-1.3 P0 functions (consistent with VMEGRPORewardEngine)
                rb = reward_engine.score_completion(
                    comp,
                    ground_truth=ground_truth,
                    prompt=prompt_text,
                    subject=subject,
                    rag_context=rag_ctx,
                    output_mode=output_mode,
                    require_json_rubric=req_json,
                    token_count=r["completion_tokens"],
                    pass1_baseline=pass1_baseline,
                    ifeval_constraints=ifeval_constraints,
                )
                breakdowns.append(rb)

            raw_rewards = [b.total_reward for b in breakdowns]
            invalid_mask = torch.tensor(
                [bool(b.invalid_internal_format) for b in breakdowns],
                dtype=torch.bool,
                device=device,
            )
            has_invalid_fmt = bool(invalid_mask.any().item())
            hit_rate = sum(1 for b in breakdowns if b.answer_reward > 0) / max(1, len(breakdowns))
            reward_tensor = torch.tensor(raw_rewards, dtype=torch.float32, device=device)
            mean_r = float(reward_tensor.mean().cpu().item())
            reward_std = float(reward_tensor.std(unbiased=False).cpu().item())
            reward_means.append(mean_r)
            answer_hits.append(hit_rate)

            # Record genuine on-policy Stage-2 math/reasoning replay pairs for Stage 3 Core-RPO
            if replay_out_path is not None:
                good_indices = [
                    i
                    for i, b in enumerate(breakdowns)
                    if b.answer_reward > 0
                    and not b.invalid_internal_format
                    and b.cjk_clean
                    and b.hallucination_or_sovereignty_penalty == 0.0
                ]
                bad_indices = [i for i, b in enumerate(breakdowns) if b.answer_reward <= 0]
                if good_indices and bad_indices:
                    best_good = max(good_indices, key=lambda idx: breakdowns[idx].total_reward)
                    worst_bad = min(bad_indices, key=lambda idx: breakdowns[idx].total_reward)
                    replay_rec = {
                        "id": f"grpo_replay_{item.get('id', prompts_scanned)}_{global_step}",
                        "subject": subject,
                        "prompt": prompt_text,
                        "rag_context": rag_ctx,
                        "output_mode": output_mode,
                        "chosen": rollouts[best_good]["completion_text"],
                        "rejected": rollouts[worst_bad]["completion_text"],
                        "source": "stage2_on_policy_grpo",
                    }
                    with replay_out_path.open("a", encoding="utf-8") as rfh:
                        rfh.write(json.dumps(replay_rec, ensure_ascii=False) + "\n")
                    replay_pairs_saved += 1

            # VAI-1.3 Eq. 15: zero-variance groups with invalid format STILL get strong negative gradient
            if reward_std < 1e-5 and not has_invalid_fmt:
                skipped_zero_var += 1
                continue

            if reward_std < 1e-5:
                advantages = torch.zeros_like(reward_tensor)
            else:
                advantages = compute_grpo_advantages(reward_tensor).squeeze(0)

            if has_invalid_fmt:
                advantages = apply_invalid_format_advantage_penalty(
                    advantages,
                    invalid_mask,
                    w_invalid=float(invalid_format_w_invalid),
                    group_size=len(rollouts),
                )

            optimizer.zero_grad(set_to_none=True)
            step_loss_accum = 0.0
            step_kl_accum = 0.0
            n_rollouts = max(1, len(rollouts))

            for r_idx, r in enumerate(rollouts):
                ids = r["full_ids"].unsqueeze(0).to(device)
                lbl = r["labels"].unsqueeze(0).to(device)
                fwd_extra: dict[str, Any] = {"use_cache": False}
                if is_looped_dense:
                    fwd_extra["num_loops"] = 2

                with torch.no_grad():
                    if using_peft:
                        saved_alpha = model.loop_alpha.detach().clone() if is_looped_dense else None
                        if is_looped_dense:
                            model.loop_alpha.data.fill_(init_ref_alpha)
                        model.eval()
                        try:
                            with peft_target.disable_adapter():
                                ref_out = model(input_ids=ids, **fwd_extra)
                        finally:
                            if is_looped_dense and saved_alpha is not None:
                                model.loop_alpha.data.copy_(saved_alpha)
                    elif ref_model is not None:
                        ref_out = ref_model(input_ids=ids, **fwd_extra)
                    else:
                        model.eval()
                        ref_out = model(input_ids=ids, **fwd_extra)
                    ref_lp = compute_sequence_logps(ref_out.logits, lbl).squeeze(0)
                    del ref_out

                model.train()
                pol_out = model(input_ids=ids, **fwd_extra)
                pol_lp = compute_sequence_logps(pol_out.logits, lbl).squeeze(0)
                old_lp = pol_lp.detach()
                del pol_out

                loss_i, m_i = compute_grpo_policy_loss(
                    policy_logps=pol_lp.unsqueeze(0),
                    old_logps=old_lp.unsqueeze(0),
                    ref_logps=ref_lp.unsqueeze(0),
                    advantages=advantages[r_idx : r_idx + 1],
                    clip_eps=clip_eps_low,
                    clip_eps_low=clip_eps_low,
                    clip_eps_high=clip_eps_high,
                    kl_beta=beta,
                )
                (loss_i / float(n_rollouts)).backward()
                step_loss_accum += m_i["grpo_total_loss"] / float(n_rollouts)
                step_kl_accum += m_i["kl_div"] / float(n_rollouts)

            mult = _cosine_lr_multiplier(global_step, max(1, max_steps), warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * mult

            torch.nn.utils.clip_grad_norm_(trainable, max_norm=max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            losses.append(step_loss_accum)

            if global_step == 1 or global_step % 5 == 0 or global_step == max_steps:
                logger.info(
                    "stage=grpo step=%d/%d scanned=%d skip0=%d reward=%.4f hit=%.2f loss=%.4f kl=%.4f replay=%d elapsed=%.1fs",
                    global_step,
                    max_steps,
                    prompts_scanned,
                    skipped_zero_var,
                    mean_r,
                    hit_rate,
                    step_loss_accum,
                    step_kl_accum,
                    replay_pairs_saved,
                    time.perf_counter() - t0,
                )

            if save_steps > 0 and global_step % save_steps == 0:
                ckpt = output_dir / f"checkpoint-{global_step}"
                _save_step_checkpoint(
                    model,
                    ckpt,
                    global_step=global_step,
                    extra_state={"mean_reward": mean_r, "replay_pairs_saved": replay_pairs_saved},
                )
                _prune_old_checkpoints(output_dir, save_total_limit=save_total_limit)

    _save_merged_checkpoint(model, final_dir, processor=processor or tokenizer, source_dir=source_model_dir)

    return {
        "stage": "grpo",
        "steps_completed": global_step,
        "resumed_from_step": start_step,
        "prompts_scanned": prompts_scanned,
        "skipped_zero_var": skipped_zero_var,
        "mean_group_reward": round(sum(reward_means) / len(reward_means), 4) if reward_means else 0.0,
        "mean_answer_hit_rate": round(sum(answer_hits) / len(answer_hits), 4) if answer_hits else 0.0,
        "final_loss": losses[-1] if losses else None,
        "replay_pairs_saved": replay_pairs_saved,
        "replay_out_path": str(replay_out_path) if replay_out_path is not None else None,
        "final_dir": str(final_dir),
    }


# ---------------------------------------------------------------------------
# Stage 3: On-Policy Light Core-RPO
# ---------------------------------------------------------------------------


def run_generic_on_policy_rpo(
    model: torch.nn.Module,
    dataloader: DataLoader,
    *,
    output_dir: Path,
    max_steps: int,
    grad_accum: int = 8,
    lr: float = 1e-6,
    beta: float = 0.1,
    rpo_alpha: float = 0.75,
    max_grad_norm: float = 0.5,
    save_steps: int = 100,
    final_model_dir: Path | None = None,
    processor: Any | None = None,
    warmup_ratio: float = 0.05,
    save_total_limit: int = 2,
    resume_from_checkpoint: str | Path | bool | None = None,
    enforce_mamba_fp32: bool = False,
    source_model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Shared Stage-3 On-Policy Light Core-RPO trainer (`DPO + rpo_alpha * NLL`) for 24B & 30B-A3B."""
    device = next(model.parameters()).device
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final_dir = Path(final_model_dir) if final_model_dir is not None else (output_dir / "final")
    is_looped_dense = isinstance(model, LoopedDenseForConditionalGeneration)
    peft_target = model.base_model if is_looped_dense else model
    using_peft = hasattr(peft_target, "disable_adapter")

    if enforce_mamba_fp32:
        _enforce_mamba_fp32_state(model)

    if is_looped_dense:
        # Freeze loop_alpha and transition norm during Stage-3 Core-RPO so depth calibration stays locked
        model.loop_alpha.requires_grad = False
        for p in model.loop_transition_norm.parameters():
            p.requires_grad = False

    resume_ckpt, start_step = _resolve_resume_checkpoint(output_dir, resume_from_checkpoint)
    if resume_ckpt is not None:
        _restore_checkpoint_weights(model, resume_ckpt)
        logger.info("Resumed Stage 3 RPO from %s at global_step=%d", resume_ckpt, start_step)

    ref_model: torch.nn.Module | None = None
    if not using_peft:
        total_params = sum(p.numel() for p in model.parameters())
        if total_params <= 20_000_000:
            ref_model = copy.deepcopy(model).eval()
            for p in ref_model.parameters():
                p.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        for name, p in model.named_parameters():
            if is_looped_dense and ("loop_alpha" in name or "loop_transition_norm" in name):
                continue
            p.requires_grad = True
        trainable = [p for p in model.parameters() if p.requires_grad]

    optimizer = _build_optimizer(trainable, lr)
    warmup_steps = max(1, int(max_steps * float(warmup_ratio))) if (warmup_ratio > 0 and max_steps > 1) else 0
    model.train()
    optimizer.zero_grad(set_to_none=True)

    global_step = start_step
    micro_step = 0
    accum_loss = 0.0
    metrics_history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    while global_step < max_steps:
        for batch in dataloader:
            if global_step >= max_steps:
                break
            c_ids = batch["chosen_input_ids"].to(device, non_blocking=True)
            c_mask = batch["chosen_attention_mask"].to(device, non_blocking=True)
            c_lbl = batch["chosen_labels"].to(device, non_blocking=True)
            r_ids = batch["rejected_input_ids"].to(device, non_blocking=True)
            r_mask = batch["rejected_attention_mask"].to(device, non_blocking=True)
            r_lbl = batch["rejected_labels"].to(device, non_blocking=True)

            fwd_extra: dict[str, Any] = {"use_cache": False}
            if is_looped_dense:
                fwd_extra["num_loops"] = 2

            with torch.no_grad():
                if using_peft:
                    model.eval()
                    with peft_target.disable_adapter():
                        ref_c_out = model(input_ids=c_ids, attention_mask=c_mask, **fwd_extra)
                        ref_r_out = model(input_ids=r_ids, attention_mask=r_mask, **fwd_extra)
                elif ref_model is not None:
                    ref_c_out = ref_model(input_ids=c_ids, attention_mask=c_mask, **fwd_extra)
                    ref_r_out = ref_model(input_ids=r_ids, attention_mask=r_mask, **fwd_extra)
                else:
                    model.eval()
                    ref_c_out = model(input_ids=c_ids, attention_mask=c_mask, **fwd_extra)
                    ref_r_out = model(input_ids=r_ids, attention_mask=r_mask, **fwd_extra)
                ref_c_logps = compute_sequence_logps(ref_c_out.logits, c_lbl)
                ref_r_logps = compute_sequence_logps(ref_r_out.logits, r_lbl)
                del ref_c_out, ref_r_out

            model.train()
            pol_c_out = model(input_ids=c_ids, attention_mask=c_mask, **fwd_extra)
            pol_c_logps = compute_sequence_logps(pol_c_out.logits, c_lbl)
            del pol_c_out

            pol_r_out = model(input_ids=r_ids, attention_mask=r_mask, **fwd_extra)
            pol_r_logps = compute_sequence_logps(pol_r_out.logits, r_lbl)
            del pol_r_out

            chosen_tok_counts = (c_lbl[:, 1:] != -100).sum(dim=-1)
            loss, step_metrics = compute_dpo_loss(
                pol_c_logps,
                pol_r_logps,
                ref_c_logps,
                ref_r_logps,
                beta=float(beta),
                nll_weight=float(rpo_alpha),
                chosen_token_counts=chosen_tok_counts,
            )
            accum_loss += float(loss.detach().cpu().item())
            (loss / max(1, grad_accum)).backward()
            micro_step += 1

            if micro_step % max(1, grad_accum) == 0:
                mult = _cosine_lr_multiplier(global_step, max(1, max_steps), warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * mult

                torch.nn.utils.clip_grad_norm_(trainable, max_norm=max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                step_loss = accum_loss / max(1, grad_accum)
                accum_loss = 0.0
                step_metrics = dict(step_metrics)
                step_metrics["total_loss"] = step_loss
                metrics_history.append(step_metrics)

                if global_step == 1 or global_step % 5 == 0 or global_step == max_steps:
                    logger.info(
                        "stage=rpo step=%d/%d loss=%.4f dpo=%.4f nll=%.4f margin=%.4f acc=%.3f elapsed=%.1fs",
                        global_step,
                        max_steps,
                        step_loss,
                        step_metrics["dpo_loss"],
                        step_metrics["nll_loss"],
                        step_metrics["reward_margin"],
                        step_metrics["reward_accuracy"],
                        time.perf_counter() - t0,
                    )

                if save_steps > 0 and global_step % save_steps == 0:
                    ckpt = output_dir / f"checkpoint-{global_step}"
                    _save_step_checkpoint(model, ckpt, global_step=global_step, extra_state=step_metrics)
                    _prune_old_checkpoints(output_dir, save_total_limit=save_total_limit)

    _save_merged_checkpoint(model, final_dir, processor=processor, source_dir=source_model_dir)

    return {
        "stage": "rpo",
        "steps_completed": global_step,
        "resumed_from_step": start_step,
        "final_metrics": metrics_history[-1] if metrics_history else {},
        "final_dir": str(final_dir),
    }


# ---------------------------------------------------------------------------
# Stage 4: Deployment Export, Quantization & Looped GGUF Parity
# ---------------------------------------------------------------------------


def _resolve_llama_cpp_dir(cfg: dict[str, Any]) -> Path:
    s4 = cfg.get("stage4_deployment", {})
    candidates = [
        s4.get("llama_cpp_dir"),
        os.environ.get("LLAMA_CPP_DIR"),
        "/opt/dlami/nvme/llama.cpp",
        "/Volumes/AISoloFounder_1TB/vme_gguf_work/llama.cpp",
    ]
    for cand in candidates:
        if cand and Path(str(cand)).is_dir():
            return Path(str(cand))
    return Path(str(s4.get("llama_cpp_dir") or os.environ.get("LLAMA_CPP_DIR") or "/opt/dlami/nvme/llama.cpp"))


def _resolve_llama_quantize_bin(llama_cpp_dir: Path) -> Path:
    for cand in (
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "llama-quantize",
    ):
        if cand.is_file():
            return cand
    which_bin = shutil.which("llama-quantize")
    return Path(which_bin) if which_bin else (llama_cpp_dir / "build" / "bin" / "llama-quantize")


def _export_a3b_nvfp4_or_fallback(
    src_model_dir: Path,
    out_dir: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Export Nemotron-3 30B-A3B via Blackwell MSE-calibrated NVFP4 (modelopt / llmcompressor) or BF16/FP8 fallback."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mamba_dtype = str(cfg.get("stage4_deployment", {}).get("mamba_state_dtype", "float32"))
    calibration = str(cfg.get("stage4_deployment", {}).get("nvfp4_calibration", "mse"))
    trust_rc = bool(cfg.get("model", {}).get("trust_remote_code", True))

    # 1. Try NVIDIA ModelOpt Blackwell MSE-calibrated NVFP4
    try:
        import modelopt.torch.quantization as mtq  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Exporting VME-A3B-Large via modelopt NVFP4 (calibration=%s, mamba_state_dtype=%s)", calibration, mamba_dtype)
        tok = AutoTokenizer.from_pretrained(str(src_model_dir), trust_remote_code=trust_rc)
        model = AutoModelForCausalLM.from_pretrained(
            str(src_model_dir),
            torch_dtype=torch.bfloat16,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=trust_rc,
        )
        _enforce_mamba_fp32_state(model)
        quant_cfg = copy.deepcopy(getattr(mtq, "NVFP4_DEFAULT_CFG", mtq.FP8_DEFAULT_CFG))

        def _calib_loop(m: torch.nn.Module) -> None:
            dev = next(m.parameters()).device
            sample = tok("Giải phương trình bậc hai x^2 - 5x + 6 = 0 theo chương trình GDPT 2018.", return_tensors="pt")
            with torch.no_grad():
                m(input_ids=sample["input_ids"].to(dev), use_cache=False)

        mtq.quantize(model, quant_cfg, forward_loop=_calib_loop)
        _enforce_mamba_fp32_state(model)
        nvfp4_dir = out_dir / "nvfp4_modelopt"
        nvfp4_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(nvfp4_dir)
        tok.save_pretrained(nvfp4_dir)
        manifest = {
            "backend": "modelopt_nvfp4",
            "calibration": calibration,
            "mamba_state_dtype": mamba_dtype,
            "output_dir": str(nvfp4_dir),
        }
        (nvfp4_dir / "vme_a3b_export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest
    except Exception as exc:
        logger.warning("modelopt NVFP4 unavailable or failed (%s); trying llmcompressor.", exc)

    # 2. Try llmcompressor NVFP4 / FP8 fallback
    try:
        from llmcompressor import oneshot  # type: ignore[import-not-found]
        from llmcompressor.modifiers.quantization import QuantizationModifier  # type: ignore[import-not-found]

        lc_dir = out_dir / "nvfp4_llmcompressor"
        lc_dir.mkdir(parents=True, exist_ok=True)
        recipe = QuantizationModifier(
            targets="Linear",
            scheme="NVFP4",
            ignore=["lm_head", "*mamba*", "*mixer*", "*A_log*", "*dt_bias*"],
        )
        oneshot(model=str(src_model_dir), recipe=recipe, output_dir=str(lc_dir))
        manifest = {
            "backend": "llmcompressor_nvfp4",
            "calibration": calibration,
            "mamba_state_dtype": mamba_dtype,
            "output_dir": str(lc_dir),
        }
        (lc_dir / "vme_a3b_export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest
    except Exception as exc:
        logger.warning("llmcompressor unavailable or failed (%s); falling back to BF16/FP8 safetensors export.", exc)

    # 3. Clean fallback: BF16/FP8 safetensors bundle + manifest
    fallback_dir = out_dir / "bf16_fp8_safetensors"
    fallback_dir.mkdir(parents=True, exist_ok=True)
    if src_model_dir.is_dir():
        for item in src_model_dir.iterdir():
            if item.is_file():
                dst = fallback_dir / item.name
                if not dst.exists():
                    shutil.copy2(item, dst)
    manifest = {
        "backend": "bf16_safetensors_fallback",
        "calibration": calibration,
        "mamba_state_dtype": mamba_dtype,
        "output_dir": str(fallback_dir),
        "note": "Install nvidia-modelopt or llmcompressor on Blackwell GPU for native NVFP4 weights.",
    }
    (fallback_dir / "vme_a3b_export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_stage4_export_and_quant(
    contender: str,
    cfg: dict[str, Any],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute Stage 4 Export, Quantization, Looped GGUF Injection, and Parity Verification."""
    if contender == "vme11":
        s4_cfg_path = Path(str(CONTENDER_CONFIGS["vme11"]["stage4"]))
        s4_cfg = yaml.safe_load(s4_cfg_path.read_text(encoding="utf-8"))
        release_dir = Path(s4_cfg["export"]["release_dir"])
        bf16_dir = release_dir / "VME-1.0-Final-BF16"
        gguf_dir = release_dir / "gguf"
        llama_cpp_dir = _resolve_llama_cpp_dir(s4_cfg)
        quant_bin = _resolve_llama_quantize_bin(llama_cpp_dir)
        base_gguf = gguf_dir / "VME-1.1-bf16.gguf"
        q4_base_gguf = gguf_dir / "VME-1.1-Q4_K_M.gguf"
        q4_looped_gguf = gguf_dir / "VME-1.1-Q4_K_M-Looped.gguf"
        q8_base_gguf = gguf_dir / "VME-1.1-Q8_0.gguf"
        q8_looped_gguf = gguf_dir / "VME-1.1-Q8_0-Looped.gguf"
        converter = llama_cpp_dir / "convert_hf_to_gguf.py"
        vme_modules_path = bf16_dir / "vme_loop_modules.safetensors"
        base_proc = "/mnt/ramdisk/models/gemma-4-12B" if Path("/mnt/ramdisk/models/gemma-4-12B").is_dir() else "google/gemma-4-12B"

        cmds = [
            [sys.executable, "-m", "train.stage4_train_gate", "--config", str(s4_cfg_path), "--skip-gate-check"],
            [
                sys.executable,
                "-m",
                "scripts.quantize_loop_aware_16gb",
                "--checkpoint-dir",
                str(bf16_dir),
                "--release-root",
                str(release_dir),
                "--calib-jsonl",
                "data/vme11/vme11_grpo_prompts.jsonl",
                "--base-processor-id",
                base_proc,
                "--qat-steps",
                str(int(s4_cfg.get("qat", {}).get("steps", 150))),
                "--report-out",
                str(release_dir / "vme11_stage4_quant_report.json"),
            ],
            [sys.executable, str(converter), str(bf16_dir), "--outfile", str(base_gguf), "--outtype", "bf16"],
            [str(quant_bin), str(base_gguf), str(q4_base_gguf), "Q4_K_M"],
            [
                sys.executable,
                "-m",
                "deploy.llama_cpp_looped.export_vme_looped_gguf",
                "--arch",
                "gemma4",
                "--input-gguf",
                str(q4_base_gguf),
                "--vme-modules",
                str(vme_modules_path),
                "--llama-cpp-dir",
                str(llama_cpp_dir),
                "--output-gguf",
                str(q4_looped_gguf),
                "--embed-vme11-chat-template",
            ],
            [str(quant_bin), str(base_gguf), str(q8_base_gguf), "Q8_0"],
            [
                sys.executable,
                "-m",
                "deploy.llama_cpp_looped.export_vme_looped_gguf",
                "--arch",
                "gemma4",
                "--input-gguf",
                str(q8_base_gguf),
                "--vme-modules",
                str(vme_modules_path),
                "--llama-cpp-dir",
                str(llama_cpp_dir),
                "--output-gguf",
                str(q8_looped_gguf),
                "--embed-vme11-chat-template",
            ],
            [
                sys.executable,
                "-m",
                "deploy.llama_cpp_looped.verify_looped_gguf_parity",
                "--llama-cpp-dir",
                str(llama_cpp_dir),
                "--unpatched-gguf",
                str(q4_base_gguf),
                "--looped-gguf",
                str(q4_looped_gguf),
                "--output-json",
                str(release_dir / "vme11_looped_gguf_parity.json"),
            ],
        ]
        if dry_run:
            return {"contender": contender, "stage": "export", "planned_commands": cmds, "status": "dry_run_ok"}

        gguf_dir.mkdir(parents=True, exist_ok=True)
        for cmd in cmds:
            logger.info("Stage 4 [vme11] executing: %s", " ".join(cmd))
            subprocess.run(cmd, check=True)
        return {"contender": contender, "stage": "export", "release_dir": str(release_dir), "status": "ok"}

    s3_final = Path(str(cfg["stage3_on_policy_rpo"].get("final_model_dir", Path(cfg["stage3_on_policy_rpo"]["output_dir"]) / "final")))
    s4 = cfg["stage4_deployment"]
    out_dir = Path(str(s4.get("output_dir", f"/opt/dlami/nvme/checkpoints/{contender}_stage4_export")))
    final_dir = Path(str(s4.get("final_model_dir", out_dir / "final")))
    llama_cpp_dir = _resolve_llama_cpp_dir(cfg)
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    quant_bin = _resolve_llama_quantize_bin(llama_cpp_dir)
    quants = list(s4.get("target_gguf_quants", ["Q4_K_M"]))

    if contender == "vme_ltf_large":
        bf16_gguf = out_dir / "VME-LTF-Large-1.1-bf16.gguf"
        cmds: list[list[str]] = [
            [sys.executable, str(converter), str(s3_final), "--outfile", str(bf16_gguf), "--outtype", "bf16"],
        ]
        quant_outputs: list[tuple[str, Path, Path]] = []
        for q in quants:
            q_gguf = out_dir / f"VME-LTF-Large-1.1-{q}.gguf"
            q_looped = final_dir / f"VME-LTF-Large-1.1-{q}-Looped.gguf"
            quant_outputs.append((q, q_gguf, q_looped))
            cmds.append([str(quant_bin), str(bf16_gguf), str(q_gguf), str(q)])
            cmds.append(
                [
                    sys.executable,
                    "-m",
                    "deploy.llama_cpp_looped.export_vme_looped_gguf",
                    "--arch",
                    "mistral3",
                    "--input-gguf",
                    str(q_gguf),
                    "--vme-modules",
                    str(s3_final / "vme_loop_modules.pt"),
                    "--loop-config",
                    str(s3_final / "vme_looped_dense_config.json"),
                    "--loop-start",
                    str(int(cfg["model"].get("prelude_layers", 10))),
                    "--loop-end",
                    str(int(cfg["model"].get("prelude_layers", 10)) + int(cfg["model"].get("core_layers", 20))),
                    "--llama-cpp-dir",
                    str(llama_cpp_dir),
                    "--output-gguf",
                    str(q_looped),
                ]
            )
        if quant_outputs:
            _, first_base, first_looped = quant_outputs[0]
            cmds.append(
                [
                    sys.executable,
                    "-m",
                    "deploy.llama_cpp_looped.verify_looped_gguf_parity",
                    "--llama-cpp-dir",
                    str(llama_cpp_dir),
                    "--unpatched-gguf",
                    str(first_base),
                    "--looped-gguf",
                    str(first_looped),
                    "--output-json",
                    str(final_dir / "vme_ltf_large_looped_gguf_parity.json"),
                ]
            )
        if dry_run:
            return {"contender": contender, "stage": "export", "planned_commands": cmds, "status": "dry_run_ok"}

        out_dir.mkdir(parents=True, exist_ok=True)
        final_dir.mkdir(parents=True, exist_ok=True)
        for cmd in cmds:
            logger.info("Stage 4 [vme_ltf_large] executing: %s", " ".join(cmd))
            subprocess.run(cmd, check=True)
        return {
            "contender": contender,
            "stage": "export",
            "gguf_quants": quants,
            "final_dir": str(final_dir),
            "status": "ok",
        }

    if contender == "vme_a3b_large":
        bf16_gguf = out_dir / "VME-A3B-Large-1.1-bf16.gguf"
        gguf_cmds: list[list[str]] = [
            [sys.executable, str(converter), str(s3_final), "--outfile", str(bf16_gguf), "--outtype", "bf16"],
        ]
        for q in quants:
            q_gguf = final_dir / f"VME-A3B-Large-1.1-{q}.gguf"
            gguf_cmds.append([str(quant_bin), str(bf16_gguf), str(q_gguf), str(q)])
        if dry_run:
            return {
                "contender": contender,
                "stage": "export",
                "nvfp4_calibration": s4.get("nvfp4_calibration", "mse"),
                "mamba_state_dtype": s4.get("mamba_state_dtype", "float32"),
                "planned_gguf_commands": gguf_cmds,
                "status": "dry_run_ok",
            }

        out_dir.mkdir(parents=True, exist_ok=True)
        final_dir.mkdir(parents=True, exist_ok=True)
        nvfp4_res = _export_a3b_nvfp4_or_fallback(s3_final, final_dir, cfg)
        gguf_executed: list[str] = []
        if converter.is_file():
            for cmd in gguf_cmds:
                logger.info("Stage 4 [vme_a3b_large] executing: %s", " ".join(cmd))
                subprocess.run(cmd, check=True)
                gguf_executed.append(" ".join(cmd))
        else:
            logger.warning("llama.cpp converter not found at %s; skipped GGUF conversion.", converter)
        return {
            "contender": contender,
            "stage": "export",
            "nvfp4_export": nvfp4_res,
            "gguf_commands_executed": gguf_executed,
            "final_dir": str(final_dir),
            "status": "ok",
        }

    raise ValueError(f"Unsupported contender for Stage 4 export: {contender}")


# ---------------------------------------------------------------------------
# Backbone & Stage Checkpoint Loading + Preflight VRAM Verification
# ---------------------------------------------------------------------------


def _patch_transformers_nemotron_compat() -> None:
    """Shim `transformers` >= 5.27 API renames needed by NVIDIA Nemotron-3-Nano-Omni remote code."""
    try:
        import transformers.integrations as ti

        if not hasattr(ti, "use_kernel_func_from_hub"):
            setattr(ti, "use_kernel_func_from_hub", lambda *a, **kw: (lambda fn: fn))
            setattr(ti, "use_kernelized_func", lambda *a, **kw: (lambda fn: fn))
    except Exception:
        pass
    try:
        import transformers.integrations.hub_kernels as hk

        orig_llk = getattr(hk, "lazy_load_kernel", None)
        if orig_llk is not None and not getattr(orig_llk, "_vme_mamba_wrapped", False):
            def _compat_lazy_load_kernel(kernel_name: str, *args: Any, **kwargs: Any) -> Any:
                res = orig_llk(kernel_name, *args, **kwargs)
                if res is not None:
                    return res
                norm = str(kernel_name).strip().lower().replace("_", "-")
                if norm == "causal-conv1d":
                    try:
                        import causal_conv1d

                        return causal_conv1d
                    except Exception:
                        return None
                if norm == "mamba-ssm":
                    try:
                        import mamba_ssm
                        import mamba_ssm.ops.triton.selective_state_update  # noqa: F401
                        import mamba_ssm.ops.triton.ssd_combined  # noqa: F401

                        return mamba_ssm
                    except Exception:
                        return None
                return None

            _compat_lazy_load_kernel._vme_mamba_wrapped = True  # type: ignore[attr-defined]
            hk.lazy_load_kernel = _compat_lazy_load_kernel  # type: ignore[assignment]
            try:
                import transformers.integrations as ti_mod

                setattr(ti_mod, "lazy_load_kernel", _compat_lazy_load_kernel)
            except Exception:
                pass
    except Exception:
        pass
    try:
        import transformers.masking_utils as mu

        orig_ccm = getattr(mu, "create_causal_mask", None)
        if orig_ccm is not None and not getattr(orig_ccm, "_vme_compat_wrapped", False):
            import inspect as _inspect

            sig_params = _inspect.signature(orig_ccm).parameters
            has_var_kw = any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in sig_params.values())

            def _compat_ccm(*args: Any, **kwargs: Any) -> Any:
                if "input_embeds" in kwargs and "inputs_embeds" not in kwargs and "inputs_embeds" in sig_params:
                    kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
                if "past_key_values" in kwargs and "cache" in sig_params and "past_key_values" not in sig_params:
                    kwargs["cache"] = kwargs.pop("past_key_values")
                for c_key in ("cache", "past_key_values"):
                    c_obj = kwargs.get(c_key)
                    if c_obj is not None and not hasattr(c_obj, "get_query_offset"):
                        setattr(
                            c_obj,
                            "get_query_offset",
                            lambda layer_idx=0, _c=c_obj: int(_c.get_seq_length(layer_idx)) if hasattr(_c, "get_seq_length") else 0,
                        )
                if not has_var_kw:
                    kwargs = {k: v for k, v in kwargs.items() if k in sig_params}
                return orig_ccm(*args, **kwargs)

            _compat_ccm._vme_compat_wrapped = True  # type: ignore[attr-defined]
            mu.create_causal_mask = _compat_ccm  # type: ignore[assignment]
    except Exception:
        pass


def _install_nemotron_omni_text_dispatch(base: torch.nn.Module) -> None:
    """Allow InternVL-style Nemotron-3-Nano-Omni to run both text-only and vision batches cleanly."""
    if not (hasattr(base, "language_model") and hasattr(base, "extract_feature")):
        return
    import types

    orig_forward = base.forward
    orig_generate = getattr(base, "generate", None)

    def _safe_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        pv = kwargs.get("pixel_values", None)
        if pv is None:
            lm_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k
                in {
                    "input_ids",
                    "attention_mask",
                    "position_ids",
                    "past_key_values",
                    "labels",
                    "inputs_embeds",
                    "use_cache",
                    "output_attentions",
                    "output_hidden_states",
                    "return_dict",
                    "cache_position",
                }
            }
            return self.language_model(*args, **lm_kwargs)
        clean_kw = {
            k: v
            for k, v in kwargs.items()
            if k
            in {
                "pixel_values",
                "input_ids",
                "attention_mask",
                "position_ids",
                "image_flags",
                "past_key_values",
                "labels",
                "inputs_embeds",
                "use_cache",
                "output_attentions",
                "output_hidden_states",
                "return_dict",
            }
        }
        if clean_kw.get("image_flags") is None and isinstance(pv, torch.Tensor):
            clean_kw["image_flags"] = torch.ones((pv.shape[0], 1), dtype=torch.long, device=pv.device)
        return orig_forward(*args, **clean_kw)

    base.forward = types.MethodType(_safe_forward, base)  # type: ignore[method-assign]

    if orig_generate is not None and hasattr(base.language_model, "generate"):

        def _safe_generate(self: Any, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("pixel_values") is None:
                gen_kw = {k: v for k, v in kwargs.items() if k not in {"pixel_values", "image_flags", "num_patches"}}
                return self.language_model.generate(*args, **gen_kw)
            return orig_generate(*args, **kwargs)

        base.generate = types.MethodType(_safe_generate, base)  # type: ignore[method-assign]


def _load_backbone_for_contender(
    contender: str,
    cfg: dict[str, Any],
    *,
    model_path_override: str | None = None,
    attach_lora: bool = True,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    lora_target_modules: list[str] | None = None,
    freeze_loop_alpha: bool = False,
    gradient_checkpointing: bool | None = None,
) -> tuple[torch.nn.Module, Any]:
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    if contender == "vme_a3b_large":
        _patch_transformers_nemotron_compat()

    m_cfg = cfg["model"]
    s1_cfg = cfg["stage1_sft"]
    base_id = str(model_path_override or m_cfg["base_model_id"])
    trust_rc = bool(m_cfg.get("trust_remote_code", False))
    dtype = torch.bfloat16 if bool(s1_cfg.get("bf16", True)) else torch.float32
    device_map = "auto" if torch.cuda.is_available() else None

    try:
        processor = AutoProcessor.from_pretrained(base_id, trust_remote_code=trust_rc)
    except Exception:
        processor = AutoTokenizer.from_pretrained(base_id, trust_remote_code=trust_rc)

    tok = _resolve_tokenizer(processor)
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token

    base = None
    last_err: Exception | None = None
    for cls in (AutoModelForImageTextToText, AutoModelForCausalLM, AutoModel):
        try:
            base = cls.from_pretrained(
                base_id,
                torch_dtype=dtype,
                device_map=device_map,
                trust_remote_code=trust_rc,
                attn_implementation=str(m_cfg.get("attn_implementation", "sdpa")),
            )
            break
        except Exception as exc:
            last_err = exc
    if base is None:
        assert last_err is not None
        raise last_err

    use_gc = bool(s1_cfg.get("gradient_checkpointing", True)) if gradient_checkpointing is None else gradient_checkpointing
    if use_gc:
        gc_enabled = False
        if hasattr(base, "gradient_checkpointing_enable"):
            try:
                base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                gc_enabled = True
            except Exception as gc_err:
                logger.warning("Top-level gradient_checkpointing_enable unsupported (%s); trying language_model.", gc_err)
        if not gc_enabled and hasattr(base, "language_model") and hasattr(base.language_model, "gradient_checkpointing_enable"):
            try:
                base.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                gc_enabled = True
            except Exception as lm_gc_err:
                logger.warning("language_model gradient_checkpointing_enable unsupported (%s); activating per-layer GC.", lm_gc_err)
        if not gc_enabled:
            import functools as _ft
            from torch.utils.checkpoint import checkpoint as _torch_ckpt

            ckpt_fn = _ft.partial(_torch_ckpt, use_reentrant=False)
            gc_layers = 0
            for mod in base.modules():
                if hasattr(mod, "gradient_checkpointing") and type(mod).__name__.endswith(("Block", "Layer", "DecoderLayer")):
                    mod.gradient_checkpointing = True
                    mod._gradient_checkpointing_func = ckpt_fn
                    gc_layers += 1
            if gc_layers > 0:
                gc_enabled = True
                logger.info("Activated direct per-layer gradient checkpointing on %d blocks.", gc_layers)
        if gc_enabled:
            if contender == "vme_a3b_large":
                # Nemotron-3 Omni assigns `inputs_embeds[selected] = ...` in-place;
                # return a non-leaf tensor with requires_grad=True so both GC and in-place scatter work.
                lm = getattr(base, "language_model", base)
                get_emb = getattr(lm, "get_input_embeddings", None)
                emb_mod = get_emb() if callable(get_emb) else None
                if emb_mod is not None:
                    def _non_leaf_grad_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                        if isinstance(out, torch.Tensor):
                            return out.detach().requires_grad_(True) + 0.0
                        return out

                    emb_mod.register_forward_hook(_non_leaf_grad_hook)
            else:
                for target_m in (base, getattr(base, "language_model", None)):
                    if target_m is not None and hasattr(target_m, "enable_input_require_grads"):
                        try:
                            target_m.enable_input_require_grads()
                        except Exception:
                            pass

    if contender == "vme_a3b_large":
        _install_nemotron_omni_text_dispatch(base)
        _enforce_mamba_fp32_state(base)

    if attach_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        r_val = int(lora_r if lora_r is not None else s1_cfg.get("lora_r", 64))
        a_val = int(lora_alpha if lora_alpha is not None else s1_cfg.get("lora_alpha", 128))
        targets = list(
            lora_target_modules
            if lora_target_modules is not None
            else s1_cfg.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
        )
        lora_exclude = s1_cfg.get("lora_exclude_modules", None)
        lora_kwargs: dict[str, Any] = {
            "r": r_val,
            "lora_alpha": a_val,
            "lora_dropout": 0.05,
            "bias": "none",
            "target_modules": targets,
            "task_type": TaskType.CAUSAL_LM,
        }
        if lora_exclude:
            lora_kwargs["exclude_modules"] = lora_exclude
        lora_cfg = LoraConfig(**lora_kwargs)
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
        looped = LoopedDenseForConditionalGeneration(base, lcfg)
        ckpt_dir = Path(base_id)
        if ckpt_dir.is_dir() and (ckpt_dir / "vme_loop_modules.pt").is_file():
            looped.load_loop_modules(ckpt_dir)
        looped.loop_alpha.requires_grad = not freeze_loop_alpha
        for p in looped.loop_transition_norm.parameters():
            p.requires_grad = not freeze_loop_alpha
        return looped, processor

    return base, processor


def run_preflight_check(
    contender: str,
    cfg: dict[str, Any],
    *,
    base_model_override: str | None = None,
    vram_limit_gib: float = 82.0,
) -> dict[str, Any]:
    """Load contender model, run 1 multimodal forward+backward + 1 cached generate(), and report peak VRAM."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    if contender == "vme11":
        from architecture.modeling_vme_loop import VME1LoopConfig, VME1LoopForConditionalGeneration
        from transformers import AutoProcessor, AutoTokenizer

        s1_cfg = yaml.safe_load(Path(str(CONTENDER_CONFIGS["vme11"]["stage1"])).read_text(encoding="utf-8"))
        base_id = str(base_model_override or s1_cfg["model"]["base_model_id"])
        try:
            processor = AutoProcessor.from_pretrained(base_id)
        except Exception:
            processor = AutoTokenizer.from_pretrained(base_id)
        loop_cfg = VME1LoopConfig(
            base_model_id=base_id,
            forbid_instruct_base=bool(s1_cfg["model"].get("forbid_instruct_base", True)),
            prelude_layers=int(s1_cfg["model"].get("prelude_layers", 12)),
            core_layers=int(s1_cfg["model"].get("core_layers", 24)),
            coda_layers=int(s1_cfg["model"].get("coda_layers", 12)),
            default_num_loops=int(s1_cfg["model"].get("num_loops", 2)),
            alpha_init=float(s1_cfg["model"].get("alpha_init", 0.0)),
        )
        model: torch.nn.Module = VME1LoopForConditionalGeneration.from_base_pretrained(
            base_id,
            loop_config=loop_cfg,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="cuda:0" if torch.cuda.is_available() else None,
        )
        model.configure_trainable_parameters("stage1_core_full_ft")
    else:
        model, processor = _load_backbone_for_contender(
            contender,
            cfg,
            model_path_override=base_model_override,
            attach_lora=True,
        )

    device = next(model.parameters()).device
    tok = _resolve_tokenizer(processor)

    # 1. Multimodal (if image_processor available) or text forward + backward
    multimodal_used = False
    enc: dict[str, Any]
    if hasattr(processor, "image_processor") and processor.image_processor is not None:
        try:
            from PIL import Image

            dummy_img = Image.new("RGB", (224, 224), color=(240, 240, 240))
            prompt_str = "Đọc ảnh biểu đồ và giải phương trình x + 2 = 5."
            if hasattr(processor, "apply_chat_template"):
                try:
                    msgs = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": prompt_str},
                            ],
                        }
                    ]
                    prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                except Exception:
                    pass
            enc = dict(processor(text=prompt_str, images=[dummy_img], return_tensors="pt"))
            multimodal_used = "pixel_values" in enc
        except Exception as exc:
            logger.warning("Multimodal preflight input fallback to text: %s", exc)
            enc = dict(tok("Giải phương trình bậc hai x^2 - 5x + 6 = 0.", return_tensors="pt"))
    else:
        enc = dict(tok("Giải phương trình bậc hai x^2 - 5x + 6 = 0.", return_tensors="pt"))

    fwd_inputs: dict[str, Any] = {}
    for k, v in enc.items():
        fwd_inputs[k] = v.to(device) if isinstance(v, torch.Tensor) else v

    labels = fwd_inputs["input_ids"].clone()
    model.train()
    out = model(**fwd_inputs, use_cache=False)
    loss = compute_sample_normalized_sft_loss(out.logits, labels)
    loss.backward()
    model.zero_grad(set_to_none=True)

    # 2. Cached generate() check
    model.eval()
    gen_inputs = tok("Tính đạo hàm của f(x) = x^3 + 2x.", return_tensors="pt")
    gen_inputs = {k: v.to(device) for k, v in gen_inputs.items() if isinstance(v, torch.Tensor)}
    with torch.no_grad():
        if isinstance(model, LoopedDenseForConditionalGeneration):
            gen_ids = model.generate(**gen_inputs, max_new_tokens=8, do_sample=False, use_cache=True, num_loops=2)
        elif hasattr(model, "generate"):
            gen_ids = model.generate(**gen_inputs, max_new_tokens=8, do_sample=False, use_cache=True)
        else:
            rolls = _sample_generic_rollouts(model, tok, "Tính đạo hàm của f(x) = x^3 + 2x.", max_new_tokens=8, greedy=True)
            gen_ids = rolls[0]["full_ids"].unsqueeze(0)

    peak_vram_gib = (
        round(torch.cuda.max_memory_allocated() / float(1024**3), 3) if torch.cuda.is_available() else 0.0
    )
    fits_ddp = peak_vram_gib <= float(vram_limit_gib)

    return {
        "contender": contender,
        "base_model": base_model_override or (cfg.get("model", {}).get("base_model_id") if cfg else "google/gemma-4-12B"),
        "multimodal_forward_backward_ok": True,
        "multimodal_pixel_values_tested": multimodal_used,
        "cached_generate_ok": True,
        "generated_seq_len": int(gen_ids.shape[-1]),
        "train_loss_probe": round(float(loss.detach().cpu().item()), 4),
        "peak_vram_gib": peak_vram_gib,
        "single_gpu_ddp_limit_gib": float(vram_limit_gib),
        "fits_single_gpu_ddp": fits_ddp,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _load_grpo_prompts(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    data_cfg = cfg["data"]
    prompts: list[dict[str, Any]] = []
    for key in ("grpo_train_file", "ifeval_grpo_file"):
        raw_p = data_cfg.get(key)
        if not raw_p:
            continue
        p = Path(str(raw_p))
        if p.is_file():
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        prompts.append(json.loads(line))
        else:
            logger.warning("GRPO prompt file not found (%s=%s); skipping.", key, p)
    return prompts


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="Controlled 3-Model VME 4-Stage Post-Training Runner")
    ap.add_argument("--contender", choices=["vme11", "vme_ltf_large", "vme_a3b_large"], required=True)
    ap.add_argument("--stage", choices=["sft", "grpo", "rpo", "export", "all"], default="sft")
    ap.add_argument(
        "--base-model-override",
        type=str,
        default=None,
        help="Optional local/ramdisk path overriding base_model_id (e.g. /mnt/ramdisk/models/...).",
    )
    ap.add_argument(
        "--resume-from-checkpoint",
        nargs="?",
        const="auto",
        default=None,
        help="Resume from latest checkpoint-* ('auto' when passed as flag) or explicit checkpoint path.",
    )
    ap.add_argument(
        "--preflight-only",
        action="store_true",
        help="Load model, run 1 multimodal forward+backward + 1 cached generate(), report peak VRAM <= 82 GiB, exit 0.",
    )
    ap.add_argument("--dry-run-synthetic", action="store_true")
    args = ap.parse_args()

    configure_blackwell_runtime()

    if args.contender == "vme11":
        cfgs = CONTENDER_CONFIGS["vme11"]
        assert isinstance(cfgs, dict)
        if args.preflight_only:
            res = run_preflight_check("vme11", {}, base_model_override=args.base_model_override)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0

        cmds: list[list[str]] = []
        if args.stage in ("sft", "all"):
            c = [sys.executable, "-m", "train.stage1_sft_colab_g4", "--config", cfgs["stage1"]]
            if args.base_model_override:
                c.extend(["--base-model-override", args.base_model_override])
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

        if args.stage in ("export", "all"):
            s4_res = run_stage4_export_and_quant("vme11", {}, dry_run=args.dry_run_synthetic)
            print(json.dumps(s4_res, indent=2, ensure_ascii=False))
        elif args.dry_run_synthetic and args.stage in ("grpo", "rpo"):
            cfg_key = "stage2" if args.stage == "grpo" else "stage3"
            print(
                json.dumps(
                    {
                        "contender": "vme11",
                        "stage": args.stage,
                        "config": cfgs[cfg_key],
                        "status": "dry_run_ok",
                    },
                    indent=2,
                )
            )
        return 0

    cfg_path = Path(str(CONTENDER_CONFIGS[args.contender]))
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if args.base_model_override:
        cfg["model"]["base_model_id"] = args.base_model_override

    if args.preflight_only:
        res = run_preflight_check(args.contender, cfg, base_model_override=args.base_model_override)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.dry_run_synthetic:
        s4_plan = (
            run_stage4_export_and_quant(args.contender, cfg, dry_run=True)
            if args.stage in ("export", "all")
            else None
        )
        summary = {
            "contender": args.contender,
            "stage": args.stage,
            "config_path": str(cfg_path),
            "base_model_id": cfg["model"]["base_model_id"],
            "stages_configured": ["stage1_sft", "stage2_grpo", "stage3_on_policy_rpo", "stage4_deployment"],
            "stage4_plan": s4_plan,
            "status": "dry_run_ok",
        }
        logger.info("Dry-run validated config for %s (%s): base=%s", args.contender, cfg_path, cfg["model"]["base_model_id"])
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    is_a3b = args.contender == "vme_a3b_large"
    s1 = cfg["stage1_sft"]
    s2 = cfg["stage2_grpo"]
    s3 = cfg["stage3_on_policy_rpo"]
    s1_final = Path(str(s1.get("final_model_dir", Path(s1["output_dir"]) / "final")))
    s2_final = Path(str(s2.get("final_model_dir", Path(s2["output_dir"]) / "final")))
    s3_final = Path(str(s3.get("final_model_dir", Path(s3["output_dir"]) / "final")))
    replay_path = Path(str(s2.get("replay_out_path", Path(s2["output_dir"]) / "on_policy_math_replay.jsonl")))

    def _effective_resume(stage_cfg: dict[str, Any]) -> str | bool | None:
        if args.resume_from_checkpoint is not None:
            return args.resume_from_checkpoint
        return bool(stage_cfg.get("resume_from_checkpoint", False))

    # Stage 1: Multimodal Sample-Normalized SFT
    if args.stage in ("sft", "all"):
        model, processor = _load_backbone_for_contender(
            args.contender,
            cfg,
            model_path_override=args.base_model_override,
            attach_lora=True,
            lora_r=int(s1.get("lora_r", 64)),
            lora_alpha=int(s1.get("lora_alpha", 128)),
            lora_target_modules=list(s1.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
            freeze_loop_alpha=False,
        )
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
        dl = DataLoader(
            ds,
            batch_sampler=sampler,
            num_workers=4 if torch.cuda.is_available() else 0,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collator,
        )
        res_s1 = run_generic_multimodal_sft(
            model,
            dl,
            output_dir=Path(s1["output_dir"]),
            final_model_dir=s1_final,
            processor=processor,
            max_steps=int(s1.get("max_steps", 1200)),
            grad_accum=int(s1.get("gradient_accumulation_steps", 8)),
            lr=float(s1.get("learning_rate", 1e-4)),
            sample_normalized_loss=bool(s1.get("sample_normalized_loss", True)),
            warmup_gate_steps=int(s1.get("warmup_gate_only_steps", 0)),
            gate_lr=float(s1.get("gate_warmup_learning_rate", 5e-4)),
            save_steps=int(s1.get("save_steps", 200)),
            warmup_ratio=float(s1.get("warmup_ratio", 0.05)),
            save_total_limit=int(s1.get("save_total_limit", 2)),
            resume_from_checkpoint=_effective_resume(s1),
            enforce_mamba_fp32=is_a3b,
            source_model_dir=cfg["model"]["base_model_id"],
        )
        print(json.dumps(res_s1, indent=2, ensure_ascii=False))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Stage 2: Multi-Environment GRPO / RLVR
    if args.stage in ("grpo", "all"):
        grpo_init = str(s1_final) if s1_final.is_dir() else str(cfg["model"]["base_model_id"])
        model, processor = _load_backbone_for_contender(
            args.contender,
            cfg,
            model_path_override=grpo_init,
            attach_lora=True,
            lora_r=int(s2.get("lora_r", 64)),
            lora_alpha=int(s2.get("lora_alpha", 128)),
            lora_target_modules=list(
                s2.get("lora_target_modules", s1.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]))
            ),
            freeze_loop_alpha=False,
        )
        prompts = _load_grpo_prompts(cfg)
        res_s2 = run_generic_grpo(
            model,
            _resolve_tokenizer(processor),
            prompts,
            output_dir=Path(s2["output_dir"]),
            final_model_dir=s2_final,
            processor=processor,
            max_steps=int(s2.get("max_steps", 450)),
            num_generations=int(s2.get("num_generations", 6)),
            temperature=float(s2.get("temperature", 0.85)),
            top_p=float(s2.get("top_p", 0.95)),
            beta=float(s2.get("beta", 0.02)),
            clip_eps_low=float(s2.get("clip_eps_low", 0.2)),
            clip_eps_high=float(s2.get("clip_eps_high", 0.28)),
            lr=float(s2.get("learning_rate", 1.5e-6)),
            repetition_penalty_weight=float(s2.get("repetition_penalty_weight", 0.2)),
            invalid_format_w_invalid=float(s2.get("invalid_format_w_invalid", -2.0)),
            contrastive_pass2=bool(s2.get("contrastive_pass2", args.contender == "vme_ltf_large")),
            token_budget_limit=int(s2.get("token_budget_limit", 2048)),
            save_steps=int(s2.get("save_steps", 100)),
            replay_out_path=replay_path,
            save_total_limit=int(s2.get("save_total_limit", 2)),
            resume_from_checkpoint=_effective_resume(s2),
            enforce_mamba_fp32=is_a3b,
            source_model_dir=grpo_init,
        )
        print(json.dumps(res_s2, indent=2, ensure_ascii=False))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Stage 3: On-Policy Light Core-RPO
    if args.stage in ("rpo", "all"):
        rpo_init = str(s2_final) if s2_final.is_dir() else (str(s1_final) if s1_final.is_dir() else str(cfg["model"]["base_model_id"]))
        model, processor = _load_backbone_for_contender(
            args.contender,
            cfg,
            model_path_override=rpo_init,
            attach_lora=True,
            lora_r=int(s3.get("lora_r", 32)),
            lora_alpha=int(s3.get("lora_alpha", 64)),
            lora_target_modules=list(
                s3.get("lora_target_modules", s1.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]))
            ),
            freeze_loop_alpha=True,
        )
        tok = _resolve_tokenizer(processor)
        rpo_ds = DPOPairDataset(
            cfg["data"]["rpo_train_file"],
            tokenizer=tok,
            max_length=int(cfg["data"].get("max_seq_length", 4096)),
            use_gemma4_native=False,
            on_policy_replay_file=replay_path if replay_path.is_file() else None,
            on_policy_math_replay_ratio=float(s3.get("on_policy_stage2_math_replay_ratio", 0.28)),
            seed=42,
        )
        pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0
        rpo_dl = DataLoader(
            rpo_ds,
            batch_size=int(s3.get("per_device_train_batch_size", 2)),
            shuffle=True,
            collate_fn=make_dpo_collate_fn(int(pad_id), pad_to_multiple_of=8),
            num_workers=4 if torch.cuda.is_available() else 0,
            pin_memory=torch.cuda.is_available(),
        )
        res_s3 = run_generic_on_policy_rpo(
            model,
            rpo_dl,
            output_dir=Path(s3["output_dir"]),
            final_model_dir=s3_final,
            processor=processor,
            max_steps=int(s3.get("max_steps", 300)),
            grad_accum=int(s3.get("gradient_accumulation_steps", 8)),
            lr=float(s3.get("learning_rate", 1.0e-6)),
            beta=float(s3.get("beta", 0.1)),
            rpo_alpha=float(s3.get("rpo_alpha", 0.75)),
            max_grad_norm=float(s3.get("max_grad_norm", 0.5)),
            save_steps=int(s3.get("save_steps", 100)),
            warmup_ratio=float(s3.get("warmup_ratio", 0.05)),
            save_total_limit=int(s3.get("save_total_limit", 2)),
            resume_from_checkpoint=_effective_resume(s3),
            enforce_mamba_fp32=is_a3b,
            source_model_dir=rpo_init,
        )
        print(json.dumps(res_s3, indent=2, ensure_ascii=False))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Stage 4: Export / Quantization / Parity
    if args.stage in ("export", "all"):
        res_s4 = run_stage4_export_and_quant(args.contender, cfg, dry_run=False)
        print(json.dumps(res_s4, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
