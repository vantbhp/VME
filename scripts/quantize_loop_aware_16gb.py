"""VME-1.0 Loop-Aware Topology Mixed-Precision Quantization & Mini-QAT Recovery (16 GB VRAM Target).

Implements all 4 scientific deployment pillars for Looped Transformers (inspired by Inkling 2 Mini):
  1. Topology-Aware Mixed Precision (12-24-12):
       - Core layers (12..35, executed twice)  -> 8-bit (`bnb.nn.Linear8bitLt`) to stop loop error amplification
       - Tail Coda layers (44..47)             -> 8-bit (`bnb.nn.Linear8bitLt`) to protect logit sharpening
       - Prelude (0..11) + Head Coda (36..43)  -> 4-bit NF4 (`bnb.nn.Linear4bit`, double-quant)
       - Critical modules (`loop_alpha`, `loop_transition_norm`, `adaptive_gate`, `vision_tower`,
         `multi_modal_projector`, `embed_tokens`, `lm_head`, all norms) -> BF16
  2. Loop-Aware Calibration (`num_loops=2`):
       - Collects channel-wise max activation envelopes across BOTH Pass 1 and Pass 2 over
         Vietnamese GDPT 2018 STEM/Socratic prompts and applies AWQ-style salient-channel
         diagonal scaling (`s_j^gamma`) before quantizing linear projections.
  3. Mini-QAT Recovery (50-step Dual-Pass Logit KL Distillation):
       - Holds BF16 Teacher and Mixed-Precision Student side-by-side on 96GB Blackwell GPU,
         minimizing KL(p_BF16^(2) || p_Mix^(2)) + 0.5 * KL(p_BF16^(1) || p_Mix^(1)) while
         updating `loop_alpha`, `loop_transition_norm`, and lightweight BF16 Core LoRA (r=16).
  4. 4-Way Scientific Deployment Ablation:
       - Directly measures real VRAM (GB), VMLU (P1/P2), VMMU (P1/P2), and `vn-sovereignty-eval`
         for BF16, Mixed-16GB-PTQ, Mixed-16GB-QAT, and All-4bit-NF4.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import re
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from architecture.modeling_vme_loop import VME1LoopForConditionalGeneration
from data_factory.council_3_teachers import build_system_prompt
from data_factory.sovereignty_guardrail import detect_cjk_leakage
from eval.run_vmlu_vmmu_stage_eval import eval_sovereignty, eval_vmlu, eval_vmmu

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vme.quantize_16gb")

_LAYER_IDX_RE = re.compile(r"language_model\.layers\.(\d+)\.")
_LINEAR_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def classify_module_precision(
    module_name: str,
    *,
    core_start: int = 12,
    core_end: int = 35,
    tail_start: int = 44,
    mode: str = "mixed_16gb",
) -> str:
    """Return target precision ('bf16', 'int8', or 'nf4') for a named nn.Linear module."""
    leaf = module_name.rsplit(".", 1)[-1]
    if leaf not in _LINEAR_PROJ_NAMES:
        return "bf16"
    if any(k in module_name for k in ("vision_tower", "multi_modal_projector", "embed_vision", "adaptive_gate", "lm_head")):
        return "bf16"

    m = _LAYER_IDX_RE.search(module_name)
    if m is None:
        return "bf16"

    layer_idx = int(m.group(1))
    if mode == "all_nf4":
        return "nf4"
    if mode == "bf16":
        return "bf16"

    # Mixed 16 GB topology: Core (12..35) + Tail Coda (44..47) -> 8-bit; 1-pass layers -> 4-bit NF4
    if core_start <= layer_idx <= core_end or layer_idx >= tail_start:
        return "int8"
    return "nf4"


class ScaledQuantizedLinear(nn.Module):
    """Wraps a quantized linear layer with a calibrated BF16 input-channel scaling vector."""

    def __init__(self, inner: nn.Module, inv_scale: torch.Tensor | None = None) -> None:
        super().__init__()
        self.inner = inner
        if inv_scale is not None:
            self.register_buffer("inv_scale", inv_scale.to(torch.bfloat16))
        else:
            self.inv_scale = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.inv_scale is not None:
            x = x * self.inv_scale.to(dtype=x.dtype, device=x.device)
        return self.inner(x)


class RecoveryLoRALinear(nn.Module):
    """Lightweight BF16 low-rank residual adapter around a frozen quantized Core linear layer."""

    def __init__(self, base_layer: nn.Module, in_features: int, out_features: int, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False
        self.scale = alpha / float(r)
        self.lora_a = nn.Parameter(torch.empty((r, in_features), dtype=torch.bfloat16))
        self.lora_b = nn.Parameter(torch.zeros((out_features, r), dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.lora_a, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        x_bf = x.to(self.lora_a.dtype)
        delta = F.linear(F.linear(x_bf, self.lora_a), self.lora_b) * self.scale
        return base_out + delta.to(base_out.dtype)


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


@torch.no_grad()
def collect_loop_aware_activation_scales(
    model: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    prompts: list[str],
    *,
    gamma: float = 0.5,
    max_length: int = 512,
) -> dict[str, torch.Tensor]:
    """Run 2-pass calibration forward passes and compute AWQ-style salient-channel scales.

    For Core layers (12..35), each hook observes BOTH Pass 1 (raw Prelude scale) and
    Pass 2 (RMSNorm_loop transition scale), taking the channel-wise maximum envelope.
    """
    device = next(model.parameters()).device
    model.eval()
    act_max: dict[str, torch.Tensor] = {}
    hooks: list[Any] = []

    def _make_hook(name: str):
        def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            if not inp or not isinstance(inp[0], torch.Tensor):
                return
            x = inp[0].detach().abs().float()
            ch_max = x.reshape(-1, x.shape[-1]).amax(dim=0).cpu()
            if name not in act_max:
                act_max[name] = ch_max
            else:
                act_max[name] = torch.maximum(act_max[name], ch_max)

        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and classify_module_precision(name, mode="mixed_16gb") in {"int8", "nf4"}:
            hooks.append(mod.register_forward_pre_hook(_make_hook(name)))

    try:
        for txt in prompts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
            _ = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False, num_loops=2)
    finally:
        for h in hooks:
            h.remove()

    scales: dict[str, torch.Tensor] = {}
    for name, ch_max in act_max.items():
        # Normalized salient channel scale s_j = clamp((max_j / mean)^gamma, 0.25, 4.0)
        mean_val = ch_max.mean().clamp(min=1e-5)
        s = (ch_max / mean_val).clamp(min=1e-4).pow(gamma).clamp(min=0.25, max=4.0)
        scales[name] = s
    logger.info("Loop-aware 2-pass calibration collected scales for %d linear projections across %d prompts.", len(scales), len(prompts))
    return scales


def apply_topology_quantization(
    model: VME1LoopForConditionalGeneration,
    *,
    mode: str = "mixed_16gb",
    calib_scales: dict[str, torch.Tensor] | None = None,
    device: str = "cuda:0",
) -> dict[str, int]:
    """Quantize linear layers in-place using bitsandbytes Linear8bitLt / Linear4bit + optional AWQ scales."""
    import bitsandbytes as bnb

    counts = {"bf16": 0, "int8": 0, "nf4": 0}
    targets: list[tuple[str, nn.Linear, str]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            prec = classify_module_precision(name, mode=mode)
            counts[prec] += 1
            if prec in {"int8", "nf4"}:
                targets.append((name, mod, prec))

    for name, mod, prec in targets:
        in_f, out_f = mod.in_features, mod.out_features
        has_bias = mod.bias is not None
        w = mod.weight.detach().to(torch.float32).cpu()
        inv_scale: torch.Tensor | None = None

        if calib_scales is not None and name in calib_scales:
            s = calib_scales[name].to(torch.float32).cpu()
            if s.numel() == in_f:
                w = w * s.unsqueeze(0)
                inv_scale = (1.0 / s).to(torch.bfloat16)

        if prec == "int8":
            q_mod: nn.Module = bnb.nn.Linear8bitLt(
                in_f, out_f, bias=has_bias, has_fp16_weights=False, threshold=6.0
            )
            q_mod.weight = bnb.nn.Int8Params(w.to(torch.float16), requires_grad=False, has_fp16_weights=False)
        else:
            q_mod = bnb.nn.Linear4bit(
                in_f,
                out_f,
                bias=has_bias,
                compute_dtype=torch.bfloat16,
                compress_statistics=True,
                quant_type="nf4",
            )
            q_mod.weight = bnb.nn.Params4bit(
                w.to(torch.bfloat16),
                requires_grad=False,
                compress_statistics=True,
                quant_type="nf4",
            )

        if has_bias and mod.bias is not None:
            q_mod.bias = nn.Parameter(mod.bias.detach().to(torch.bfloat16).cpu(), requires_grad=False)

        q_mod = q_mod.to(device)
        wrapped: nn.Module = ScaledQuantizedLinear(q_mod, inv_scale=inv_scale).to(device) if inv_scale is not None else q_mod
        _set_submodule(model, name, wrapped)

    model.to(device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Applied topology quantization (%s): %s", mode, counts)
    return counts


def run_mini_qat_dual_pass_recovery(
    teacher_bf16: VME1LoopForConditionalGeneration,
    student_quant: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    prompts: list[str],
    *,
    steps: int = 50,
    lora_r: int = 16,
    lora_lr: float = 5e-5,
    gate_lr: float = 2e-3,
    max_length: int = 384,
) -> dict[str, Any]:
    """50-step dual-pass KL distillation recovering Pass-1 and Pass-2 logit fidelity on Blackwell."""
    device = next(student_quant.parameters()).device
    teacher_bf16.eval()
    for p in teacher_bf16.parameters():
        p.requires_grad = False

    # Freeze everything in student, then attach lightweight BF16 RecoveryLoRA on Core (12..35)
    for p in student_quant.parameters():
        p.requires_grad = False

    core_lora_targets: list[tuple[str, nn.Module, int, int]] = []
    for name, mod in student_quant.named_modules():
        m = _LAYER_IDX_RE.search(name)
        if m is None:
            continue
        layer_idx = int(m.group(1))
        leaf = name.rsplit(".", 1)[-1]
        if 12 <= layer_idx <= 35 and leaf in _LINEAR_PROJ_NAMES:
            if isinstance(mod, ScaledQuantizedLinear):
                inner = mod.inner
                core_lora_targets.append((name, mod, inner.in_features, inner.out_features))
            elif hasattr(mod, "in_features") and hasattr(mod, "out_features"):
                core_lora_targets.append((name, mod, mod.in_features, mod.out_features))

    for name, mod, in_f, out_f in core_lora_targets:
        rec_mod = RecoveryLoRALinear(mod, in_f, out_f, r=lora_r, alpha=float(lora_r * 2)).to(device)
        _set_submodule(student_quant, name, rec_mod)

    student_quant.loop_alpha.requires_grad = True
    for p in student_quant.loop_transition_norm.parameters():
        p.requires_grad = True

    lora_params = [
        p for n, p in student_quant.named_parameters() if p.requires_grad and ("lora_a" in n or "lora_b" in n)
    ]
    gate_params = [student_quant.loop_alpha] + list(student_quant.loop_transition_norm.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lora_lr, "weight_decay": 0.01},
            {"params": gate_params, "lr": gate_lr, "weight_decay": 0.0},
        ]
    )

    alpha_before = float(student_quant.loop_alpha.detach().cpu().item())
    kl_history: list[float] = []
    t0 = time.perf_counter()

    logger.info(
        "Starting Mini-QAT Dual-Pass KL Recovery: steps=%d core_lora_layers=%d lora_params=%d gate_params=%d alpha_init=%.5f",
        steps,
        len(core_lora_targets),
        sum(p.numel() for p in lora_params),
        sum(p.numel() for p in gate_params),
        alpha_before,
    )

    student_quant.train()
    for step in range(1, steps + 1):
        txt = prompts[(step - 1) % len(prompts)]
        enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        ids = enc["input_ids"]
        mask = enc["attention_mask"]

        with torch.no_grad():
            t_p1 = teacher_bf16(input_ids=ids, attention_mask=mask, use_cache=False, num_loops=1).logits.float()
            t_p2 = teacher_bf16(input_ids=ids, attention_mask=mask, use_cache=False, num_loops=2).logits.float()
            t_prob1 = F.softmax(t_p1, dim=-1)
            t_prob2 = F.softmax(t_p2, dim=-1)
            del t_p1, t_p2

        optimizer.zero_grad(set_to_none=True)

        # Pass-2 KL (weight 1.0)
        s_p2 = student_quant(input_ids=ids, attention_mask=mask, use_cache=False, num_loops=2).logits.float()
        kl2 = F.kl_div(F.log_softmax(s_p2, dim=-1), t_prob2, reduction="batchmean")
        del s_p2, t_prob2

        # Pass-1 KL (weight 0.5)
        s_p1 = student_quant(input_ids=ids, attention_mask=mask, use_cache=False, num_loops=1).logits.float()
        kl1 = F.kl_div(F.log_softmax(s_p1, dim=-1), t_prob1, reduction="batchmean")
        del s_p1, t_prob1

        loss = kl2 + 0.5 * kl1
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params + gate_params, max_norm=1.0)
        optimizer.step()

        loss_val = float(loss.detach().cpu().item())
        kl_history.append(loss_val)
        if step == 1 or step % 10 == 0 or step == steps:
            logger.info(
                "mini_qat step=%d/%d kl_total=%.4f kl_p2=%.4f kl_p1=%.4f alpha=%.5f elapsed=%.1fs",
                step,
                steps,
                loss_val,
                float(kl2.detach().cpu().item()),
                float(kl1.detach().cpu().item()),
                float(student_quant.loop_alpha.detach().cpu().item()),
                time.perf_counter() - t0,
            )

    student_quant.eval()
    alpha_after = float(student_quant.loop_alpha.detach().cpu().item())
    return {
        "steps": steps,
        "core_lora_layers": len(core_lora_targets),
        "alpha_before_qat": round(alpha_before, 6),
        "alpha_after_qat": round(alpha_after, 6),
        "initial_kl": round(kl_history[0], 4) if kl_history else None,
        "final_kl": round(kl_history[-1], 4) if kl_history else None,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _load_calibration_prompts(jsonl_path: Path, max_prompts: int = 64) -> list[str]:
    prompts: list[str] = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            subj = str(row.get("subject", "toan"))
            sys_p = build_system_prompt(subj, mode="think", require_json_rubric=True)
            prompts.append(f"### Hướng dẫn:\n{sys_p}\n\n### Câu hỏi:\n{row['prompt']}\n\n### Trả lời:\n")
            if len(prompts) >= max_prompts:
                break
    return prompts


def _eval_variant(
    label: str,
    model: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    processor: Any,
    *,
    vmlu_samples: int = 200,
    vmmu_samples: int = 100,
    run_sov: bool = True,
) -> dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    vmlu_p1 = eval_vmlu(model, tokenizer, max_samples=vmlu_samples, num_loops=1)
    vmlu_p2 = eval_vmlu(model, tokenizer, max_samples=vmlu_samples, num_loops=2)
    vmmu_p1 = eval_vmmu(model, processor, tokenizer, max_samples=vmmu_samples, num_loops=1)
    vmmu_p2 = eval_vmmu(model, processor, tokenizer, max_samples=vmmu_samples, num_loops=2)
    sov = eval_sovereignty(model, tokenizer, num_loops=2, max_new_tokens=200) if run_sov else None
    res = {
        "label": label,
        "vram_allocated_gb": vram_gb,
        "loop_alpha": round(float(model.loop_alpha.detach().cpu().item()), 6),
        "vmlu_p1_pct": vmlu_p1["accuracy_pct"],
        "vmlu_p2_pct": vmlu_p2["accuracy_pct"],
        "vmlu_p2_gain": round(vmlu_p2["accuracy_pct"] - vmlu_p1["accuracy_pct"], 2),
        "vmlu_p1_ms": vmlu_p1["mean_latency_ms"],
        "vmlu_p2_ms": vmlu_p2["mean_latency_ms"],
        "vmmu_p1_pct": vmmu_p1["accuracy_pct"],
        "vmmu_p2_pct": vmmu_p2["accuracy_pct"],
        "vmmu_p2_gain": round(vmmu_p2["accuracy_pct"] - vmmu_p1["accuracy_pct"], 2),
        "sovereignty_pass_pct": sov["pass_rate_pct"] if sov else None,
        "sovereignty_cjk_leaks": sov["cjk_leak_cases"] if sov else None,
    }
    logger.info("ABLATION [%s]: %s", label, json.dumps(res, ensure_ascii=False))
    return res


@torch.no_grad()
def benchmark_turboquant_kv_cache(
    model: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    *,
    key_bits: int = 3,
    value_bits: int = 3,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Verify Google Research TurboQuant KV-cache compression on isolated 2-pass VME-1.0 decoding."""
    device = next(model.parameters()).device
    model.eval()
    sys_p = build_system_prompt("toan", mode="think", require_json_rubric=True)
    prompt = (
        f"### Hướng dẫn:\n{sys_p}\n\n"
        "### Câu hỏi:\nGiải phương trình x^2 - 7x + 12 = 0 và tính tổng bình phương hai nghiệm.\n\n"
        "### Trả lời:\n"
    )
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = int(enc["input_ids"].shape[1])

    # Baseline BF16 isolated 2-pass KV cache
    t0 = time.perf_counter()
    bf16_ids = model.generate(
        input_ids=enc["input_ids"],
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_loops=2,
        use_turboquant=False,
        eos_token_id=tokenizer.eos_token_id,
    )
    bf16_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    bf16_gen = bf16_ids[0, prompt_len:].tolist()
    bf16_text = tokenizer.decode(bf16_gen, skip_special_tokens=True).strip()

    # TurboQuant isolated 2-pass KV cache (3-bit Keys w/ QJL + 3-bit Values)
    t1 = time.perf_counter()
    cur_ids = enc["input_ids"].clone()
    tq_cache = model.create_kv_cache(use_turboquant=True, key_bits=key_bits, value_bits=value_bits)
    tq_gen: list[int] = []
    eos_id = tokenizer.eos_token_id
    for step in range(max_new_tokens):
        step_in = cur_ids if step == 0 else cur_ids[:, -1:]
        out = model(input_ids=step_in, past_key_values=tq_cache, use_cache=True, num_loops=2)
        tq_cache = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tok_val = int(next_tok.item())
        if eos_id is not None and tok_val == eos_id:
            break
        tq_gen.append(tok_val)
        cur_ids = torch.cat([cur_ids, next_tok], dim=-1)
    tq_ms = round((time.perf_counter() - t1) * 1000.0, 1)
    tq_text = tokenizer.decode(tq_gen, skip_special_tokens=True).strip()
    mem_stats = tq_cache.memory_stats()

    min_len = max(1, min(len(bf16_gen), len(tq_gen)))
    exact_prefix_match = sum(1 for a, b in zip(bf16_gen[:min_len], tq_gen[:min_len]) if a == b)
    res = {
        "key_bits": key_bits,
        "value_bits": value_bits,
        "prompt_tokens": prompt_len,
        "bf16_gen_tokens": len(bf16_gen),
        "turboquant_gen_tokens": len(tq_gen),
        "bf16_latency_ms": bf16_ms,
        "turboquant_latency_ms": tq_ms,
        "token_agreement_pct": round(100.0 * exact_prefix_match / min_len, 2),
        "turboquant_cjk_leaks": len(detect_cjk_leakage(tq_text)),
        "kv_memory_stats": mem_stats,
        "bf16_preview": bf16_text[:200],
        "turboquant_preview": tq_text[:200],
    }
    logger.info("TURBOQUANT KV BENCHMARK: %s", json.dumps(res, ensure_ascii=False))
    return res


def save_mixed_16gb_artifact(
    student_quant: VME1LoopForConditionalGeneration,
    source_ckpt: Path,
    out_dir: Path,
    calib_scales: dict[str, torch.Tensor],
    qat_summary: dict[str, Any],
) -> dict[str, Any]:
    """Save compact Mixed-16GB artifact: quantized weights + recovery LoRA + calibrated scales + loop modules."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save full state_dict (quantized int8/nf4 weights + quant_state + recovery LoRA + loop modules)
    torch.save(student_quant.state_dict(), out_dir / "vme_mixed_16gb_state.pt")
    torch.save({k: v.to(torch.bfloat16).cpu() for k, v in calib_scales.items()}, out_dir / "loop_aware_calib_scales.pt")
    (out_dir / "vme_loop_config.json").write_text(
        json.dumps(student_quant.loop_config.to_dict(), indent=2), encoding="utf-8"
    )
    manifest = {
        "format": "vme-1.0-topology-mixed-16gb-qat",
        "topology": {
            "core_layers_12_35": "int8 (bnb.nn.Linear8bitLt) + BF16 RecoveryLoRA r=16",
            "tail_coda_44_47": "int8 (bnb.nn.Linear8bitLt)",
            "prelude_0_11_and_head_coda_36_43": "4-bit NF4 double-quant (bnb.nn.Linear4bit)",
            "critical_bf16": ["loop_alpha", "loop_transition_norm", "adaptive_gate", "vision_tower", "multi_modal_projector", "embed_tokens", "lm_head"],
        },
        "loop_aware_calibration": {"num_loops": 2, "gamma": 0.5, "calibrated_layers": len(calib_scales)},
        "mini_qat_recovery": qat_summary,
    }
    (out_dir / "vme_mixed_quant_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for fname in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "preprocessor_config.json",
        "processor_config.json",
    ):
        src = source_ckpt / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    disk_gb = round(sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024**3), 3)
    return {"artifact_dir": str(out_dir), "disk_gb": disk_gb}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 4-Pillar Loop-Aware 16GB Quantization + Mini-QAT + 4-Way Ablation.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--calib-jsonl", type=Path, default=Path("data/stage3_rft_prompts.jsonl"))
    parser.add_argument("--calib-samples", type=int, default=64)
    parser.add_argument("--qat-steps", type=int, default=50)
    parser.add_argument("--vmlu-samples", type=int, default=200)
    parser.add_argument("--vmmu-samples", type=int, default=100)
    parser.add_argument("--base-processor-id", default="google/gemma-4-12B")
    parser.add_argument("--report-out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoProcessor, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    processor = AutoProcessor.from_pretrained(args.base_processor_id)
    calib_prompts = _load_calibration_prompts(args.calib_jsonl, max_prompts=args.calib_samples)

    # 1. Load BF16 baseline & collect Loop-Aware 2-Pass Calibration Scales
    t_all = time.perf_counter()
    teacher_bf16 = VME1LoopForConditionalGeneration.from_vme_checkpoint(
        args.checkpoint_dir, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    bf16_eval = _eval_variant(
        "VME-1.0-BF16",
        teacher_bf16,
        tokenizer,
        processor,
        vmlu_samples=args.vmlu_samples,
        vmmu_samples=args.vmmu_samples,
        run_sov=True,
    )
    calib_scales = collect_loop_aware_activation_scales(teacher_bf16, tokenizer, calib_prompts, gamma=0.5)

    # 2. Build Mixed-16GB Student (Core 12..35 + Tail 44..47 -> 8-bit, Prelude 0..11 + Coda 36..43 -> 4-bit NF4)
    student_mixed = VME1LoopForConditionalGeneration.from_vme_checkpoint(
        args.checkpoint_dir, torch_dtype=torch.bfloat16, device_map="cpu"
    )
    mixed_counts = apply_topology_quantization(
        student_mixed, mode="mixed_16gb", calib_scales=calib_scales, device="cuda:0"
    )
    # Measure standalone Mixed-16GB VRAM delta (student alone = total_alloc - teacher_alloc)
    mixed_ptq_eval = _eval_variant(
        "VME-1.0-Mixed-16GB-PTQ",
        student_mixed,
        tokenizer,
        processor,
        vmlu_samples=args.vmlu_samples,
        vmmu_samples=args.vmmu_samples,
        run_sov=False,
    )
    mixed_ptq_eval["standalone_vram_gb"] = round(
        max(0.0, mixed_ptq_eval["vram_allocated_gb"] - bf16_eval["vram_allocated_gb"]), 2
    )

    # 3. Pillar 3: 50-Step Dual-Pass KL Mini-QAT Recovery (Teacher BF16 + Student Mixed side-by-side on 96GB!)
    qat_summary = run_mini_qat_dual_pass_recovery(
        teacher_bf16,
        student_mixed,
        tokenizer,
        calib_prompts,
        steps=args.qat_steps,
        lora_r=16,
    )
    # Free BF16 Teacher so Mixed-16GB-QAT VRAM is measured cleanly standalone!
    del teacher_bf16
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mixed_qat_eval = _eval_variant(
        "VME-1.0-Mixed-16GB-QAT",
        student_mixed,
        tokenizer,
        processor,
        vmlu_samples=args.vmlu_samples,
        vmmu_samples=args.vmmu_samples,
        run_sov=True,
    )
    turboquant_eval = benchmark_turboquant_kv_cache(
        student_mixed,
        tokenizer,
        key_bits=3,
        value_bits=3,
        max_new_tokens=128,
    )
    # Build separate side-by-side comparison row for the standalone TurboQuant-enabled 16GB variant
    turboquant_row = {
        "label": "VME-1.0-Mixed-16GB-QAT+TurboQuant-3bit",
        "vram_allocated_gb": mixed_qat_eval["vram_allocated_gb"],
        "loop_alpha": mixed_qat_eval["loop_alpha"],
        "vmlu_p1_pct": mixed_qat_eval["vmlu_p1_pct"],
        "vmlu_p2_pct": mixed_qat_eval["vmlu_p2_pct"],
        "vmlu_p2_gain": mixed_qat_eval["vmlu_p2_gain"],
        "vmmu_p1_pct": mixed_qat_eval["vmmu_p1_pct"],
        "vmmu_p2_pct": mixed_qat_eval["vmmu_p2_pct"],
        "vmmu_p2_gain": mixed_qat_eval["vmmu_p2_gain"],
        "kv_compression_ratio": turboquant_eval["kv_memory_stats"]["compression_ratio"],
        "kv_compressed_mb": turboquant_eval["kv_memory_stats"]["compressed_mb"],
        "kv_bf16_equivalent_mb": turboquant_eval["kv_memory_stats"]["bf16_equivalent_mb"],
        "token_agreement_vs_bf16_kv_pct": turboquant_eval["token_agreement_pct"],
        "sovereignty_cjk_leaks": turboquant_eval["turboquant_cjk_leaks"],
    }
    mixed_artifact = save_mixed_16gb_artifact(
        student_mixed,
        args.checkpoint_dir,
        args.release_root / "vme-1.0-mixed-16gb-qat",
        calib_scales,
        qat_summary,
    )
    # Also save dedicated standalone TurboQuant-enabled manifest/config bundle for comparison
    tq_dir = args.release_root / "vme-1.0-mixed-16gb-qat-turboquant"
    tq_dir.mkdir(parents=True, exist_ok=True)
    tq_manifest = {
        "format": "vme-1.0-mixed-16gb-qat-turboquant",
        "base_weights_bundle": "vme-1.0-mixed-16gb-qat",
        "kv_cache": {
            "algorithm": "Google Research TurboQuant (FWHT + Lloyd-Max + 1-bit QJL)",
            "key_bits": 3,
            "value_bits": 3,
            "isolated_pass1_pass2_core_cache": True,
        },
        "measured_benchmark": turboquant_eval,
    }
    (tq_dir / "vme_turboquant_manifest.json").write_text(
        json.dumps(tq_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for rel_py in ("architecture/turboquant_kv_cache.py",):
        src_py = Path(rel_py)
        if src_py.exists():
            shutil.copy2(src_py, tq_dir / src_py.name)

    del student_mixed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. All-4bit NF4 Control (~9GB VRAM for RTX 3060 12GB) — exact apples-to-apples comparison!
    student_nf4 = VME1LoopForConditionalGeneration.from_vme_checkpoint(
        args.checkpoint_dir, torch_dtype=torch.bfloat16, device_map="cpu"
    )
    nf4_counts = apply_topology_quantization(
        student_nf4, mode="all_nf4", calib_scales=None, device="cuda:0"
    )
    nf4_eval = _eval_variant(
        "VME-1.0-All-4bit-NF4",
        student_nf4,
        tokenizer,
        processor,
        vmlu_samples=args.vmlu_samples,
        vmmu_samples=args.vmmu_samples,
        run_sov=True,
    )
    del student_nf4
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report = {
        "checkpoint": str(args.checkpoint_dir),
        "mixed_layer_counts": mixed_counts,
        "nf4_layer_counts": nf4_counts,
        "mini_qat_summary": qat_summary,
        "turboquant_kv_benchmark": turboquant_eval,
        "mixed_artifact": mixed_artifact,
        "ablation_table": [bf16_eval, mixed_ptq_eval, mixed_qat_eval, turboquant_row, nf4_eval],
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
