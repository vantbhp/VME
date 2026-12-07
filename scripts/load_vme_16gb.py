"""Official 16 GB VRAM Loader & CLI Runner for VME-1.0 (RTX 5060 16GB / 4060 Ti / Colab T4 16GB).

Supports all 3 published Hugging Face subfolders in `vantbhp/VME-1.0` with full
12-24-12 Looped Transformer execution (Pass-1 48L, Pass-2 72L, Adaptive Depth Gate)
and optional Google Research TurboQuant-3bit KV cache compression (5.175x):

  1. `mixed-16gb-qat` (`vme-1.0-mixed-16gb-qat`, ~10.23 GB VRAM)
       Reconstructs the exact Topology-Aware Mixed Precision skeleton (Core 12..35 +
       Tail 44..47 in 8-bit INT8 + Core RecoveryLoRA r=16; Prelude 0..11 + Head Coda
       36..43 in 4-bit NF4 double-quant; critical modules in BF16/FP16) on meta/CPU
       without ever allocating 22 GB BF16 weights, then loads state weights directly.
  2. `4bit-nf4` (`vme-1.0-4bit-nf4`, ~7.15 GB VRAM)
       Standard Hugging Face `safetensors` + `bitsandbytes` 4-bit NF4 bundle.
       Fastest cold start on Colab T4 16GB, RTX 3060 12GB, or RTX 4060 8GB.
  3. `bf16` (`vme-1.0-bf16`, ~22.28 GB VRAM)
       Full BF16 weights + Adaptive Depth Gate (`vme_loop_modules.safetensors` / `.pt`).

Example CLI usage:
    python -m scripts.load_vme_16gb --variant 4bit-nf4 --turboquant-kv \\
        --prompt "Giải phương trình x^2 - 7x + 12 = 0 theo hướng dẫn từng bước."
    python -m scripts.load_vme_16gb --variant mixed-16gb-qat --loop-mode adaptive --turboquant-kv \\
        --prompt "Hoàng Sa và Trường Sa thuộc chủ quyền của quốc gia nào?"
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
import torch.nn as nn

from architecture.modeling_vme_loop import (
    VME1LoopConfig,
    VME1LoopForConditionalGeneration,
)
from architecture.prompt_format import (
    OutputMode,
    apply_vme11_chat_template,
    format_gemma4_native_prompt,
    strip_trailing_rubric_json,
)
from architecture.turboquant_kv_cache import TurboQuantDynamicCache
from scripts.quantize_loop_aware_16gb import (
    RecoveryLoRALinear,
    ScaledQuantizedLinear,
    classify_module_precision,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vme.load_16gb")

DEFAULT_REPO_ID = "vantbhp/VME-1.0"
VARIANT_SUBFOLDERS = {
    "mixed-16gb-qat": "vme-1.0-mixed-16gb-qat",
    "4bit-nf4": "vme-1.0-4bit-nf4",
    "bf16": "vme-1.0-bf16",
}
_LAYER_IDX_RE = re.compile(r"language_model\.layers\.(\d+)\.")
_LINEAR_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def select_compute_dtype(explicit_dtype: str | None = None) -> torch.dtype:
    """Pick BF16 on Ampere/Ada/Blackwell (cc >= 8) and FP16 on Turing/T4 (cc < 8)."""
    if explicit_dtype:
        norm = explicit_dtype.lower().strip()
        if norm in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if norm in {"fp16", "float16"}:
            return torch.float16
        if norm in {"fp32", "float32"}:
            return torch.float32
        raise ValueError(f"Unsupported dtype: {explicit_dtype}")

    if torch.cuda.is_available():
        major, _minor = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.bfloat16


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def _resolve_variant_dir(repo_or_dir: str, variant: str, cache_dir: str | None = None) -> Path:
    """Return a local directory for the requested VME-1.0 variant (downloading from HF if needed)."""
    local_candidate = Path(repo_or_dir)
    if local_candidate.exists() and local_candidate.is_dir():
        sub = VARIANT_SUBFOLDERS.get(variant)
        if sub and (local_candidate / sub).is_dir():
            return local_candidate / sub
        return local_candidate

    from huggingface_hub import snapshot_download

    subfolder = VARIANT_SUBFOLDERS[variant]
    root_path = snapshot_download(
        repo_id=repo_or_dir,
        allow_patterns=[f"{subfolder}/*"],
        cache_dir=cache_dir,
    )
    return Path(root_path) / subfolder


def build_mixed_16gb_skeleton(
    model: VME1LoopForConditionalGeneration,
    *,
    calib_scale_names: set[str],
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, int]:
    """Replace nn.Linear projections in-place with INT8/NF4 + ScaledQuantizedLinear + RecoveryLoRA skeleton.

    Uses zero BF16 GPU allocation so `load_state_dict` can populate quantized weights directly
    into ~10.23 GB VRAM on 16 GB consumer GPUs (RTX 5060 / RTX 4060 Ti / Colab T4).
    """
    import bitsandbytes as bnb

    counts = {"bf16": 0, "int8": 0, "nf4": 0, "core_lora": 0}
    targets: list[tuple[str, nn.Linear, str]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            prec = classify_module_precision(name, mode="mixed_16gb")
            counts[prec] += 1
            if prec in {"int8", "nf4"}:
                targets.append((name, mod, prec))

    for name, mod, prec in targets:
        in_f, out_f = mod.in_features, mod.out_features
        has_bias = mod.bias is not None
        if prec == "int8":
            q_mod: nn.Module = bnb.nn.Linear8bitLt(
                in_f,
                out_f,
                bias=has_bias,
                has_fp16_weights=False,
                threshold=6.0,
            )
        else:
            q_mod = bnb.nn.Linear4bit(
                in_f,
                out_f,
                bias=has_bias,
                compute_dtype=compute_dtype,
                compress_statistics=True,
                quant_type="nf4",
            )

        wrapped: nn.Module = (
            ScaledQuantizedLinear(q_mod, inv_scale=torch.ones(in_f, dtype=compute_dtype))
            if name in calib_scale_names
            else q_mod
        )

        m = _LAYER_IDX_RE.search(name)
        leaf = name.rsplit(".", 1)[-1]
        if m is not None and 12 <= int(m.group(1)) <= 35 and leaf in _LINEAR_PROJ_NAMES:
            wrapped = RecoveryLoRALinear(wrapped, in_f, out_f, r=lora_r, alpha=lora_alpha)
            counts["core_lora"] += 1

        _set_submodule(model, name, wrapped)

    return counts


def _load_mixed_state_dict(variant_dir: Path) -> dict[str, Any]:
    """Load Mixed-16GB state dict (prefers zero-pickle safetensors if available, else .pt)."""
    st_path = variant_dir / "vme_mixed_16gb_state.safetensors"
    if st_path.exists():
        from safetensors.torch import load_file as safetensors_load_file

        logger.info("Loading zero-pickle safetensors weights from %s", st_path)
        return dict(safetensors_load_file(str(st_path), device="cpu"))

    pt_path = variant_dir / "vme_mixed_16gb_state.pt"
    if not pt_path.exists():
        raise FileNotFoundError(
            f"Neither vme_mixed_16gb_state.safetensors nor vme_mixed_16gb_state.pt found in {variant_dir}"
        )
    logger.info("Loading PyTorch quantized state dict from %s", pt_path)
    return torch.load(pt_path, map_location="cpu", weights_only=False)


def _load_calib_scale_names(variant_dir: Path) -> set[str]:
    st_path = variant_dir / "loop_aware_calib_scales.safetensors"
    if st_path.exists():
        from safetensors import safe_open

        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            return set(f.keys())

    pt_path = variant_dir / "loop_aware_calib_scales.pt"
    if pt_path.exists():
        scales = torch.load(pt_path, map_location="cpu", weights_only=True)
        return set(scales.keys())
    return set()


def load_vme_model(
    repo_or_dir: str = DEFAULT_REPO_ID,
    *,
    variant: str = "4bit-nf4",
    device: str | None = None,
    explicit_dtype: str | None = None,
    cache_dir: str | None = None,
) -> tuple[VME1LoopForConditionalGeneration, Any, Path]:
    """Load any VME-1.0 variant (`4bit-nf4`, `mixed-16gb-qat`, `bf16`) with full Looped support."""
    if variant not in VARIANT_SUBFOLDERS:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list(VARIANT_SUBFOLDERS)}.")

    target_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    compute_dtype = select_compute_dtype(explicit_dtype)
    variant_dir = _resolve_variant_dir(repo_or_dir, variant, cache_dir=cache_dir)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(variant_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    loop_cfg_path = variant_dir / "vme_loop_config.json"
    loop_cfg = (
        VME1LoopConfig.from_json(loop_cfg_path)
        if loop_cfg_path.exists()
        else VME1LoopConfig()
    )

    if variant == "bf16":
        model = VME1LoopForConditionalGeneration.from_vme_checkpoint(
            variant_dir,
            torch_dtype=compute_dtype,
            device_map="auto" if target_device.startswith("cuda") else target_device,
        )
        return model.eval(), tokenizer, variant_dir

    if variant == "4bit-nf4":
        base_model = AutoModelForCausalLM.from_pretrained(
            str(variant_dir),
            device_map="auto" if target_device.startswith("cuda") else target_device,
            low_cpu_mem_usage=True,
        )
        model = VME1LoopForConditionalGeneration(base_model, loop_cfg)
        model.load_vme_modules(variant_dir)
        return model.eval(), tokenizer, variant_dir

    # variant == "mixed-16gb-qat"
    hf_cfg = AutoConfig.from_pretrained(str(variant_dir))
    with torch.device("meta"):
        base_skeleton = AutoModelForCausalLM.from_config(hf_cfg, torch_dtype=compute_dtype)
        model = VME1LoopForConditionalGeneration(base_skeleton, loop_cfg)

    calib_names = _load_calib_scale_names(variant_dir)
    manifest_path = variant_dir / "vme_mixed_quant_manifest.json"
    lora_r = 16
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        topo_str = str(manifest.get("topology", {}).get("core_layers_12_35", ""))
        m_r = re.search(r"r=(\d+)", topo_str)
        if m_r:
            lora_r = int(m_r.group(1))

    counts = build_mixed_16gb_skeleton(
        model,
        calib_scale_names=calib_names,
        lora_r=lora_r,
        lora_alpha=float(lora_r * 2),
        compute_dtype=compute_dtype,
    )
    logger.info("Reconstructed Mixed-16GB-QAT skeleton: %s", counts)

    state_dict = _load_mixed_state_dict(variant_dir)
    # Materialize meta tensors on CPU before loading weights, then move to target GPU
    model.to_empty(device="cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    logger.info(
        "Loaded Mixed-16GB-QAT weights: missing=%d unexpected=%d -> moving to %s",
        len(missing),
        len(unexpected),
        target_device,
    )
    del state_dict
    model = model.to(target_device).eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        vram_gb = torch.cuda.memory_allocated() / (1024**3)
        logger.info("VME-1.0 Mixed-16GB-QAT ready on %s (VRAM allocated: %.2f GB)", target_device, vram_gb)
    return model, tokenizer, variant_dir


@torch.no_grad()
def generate_response(
    model: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    prompt: str,
    *,
    system_prompt: str | None = None,
    rag_context: str | list[dict[str, Any]] | None = None,
    output_mode: OutputMode = "tutor",
    strip_rubric: bool = True,
    loop_mode: str = "adaptive",
    turboquant_kv: bool = False,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Generate a response using Pass-1, Pass-2, or Adaptive Depth Gate (+ optional TurboQuant-3bit KV)."""
    use_v11_native = bool(getattr(tokenizer, "chat_template", None)) and "<start_of_turn>" in str(
        getattr(tokenizer, "chat_template", "")
    )
    if use_v11_native:
        full_prompt = format_gemma4_native_prompt(
            prompt,
            system_prompt=system_prompt,
            rag_context=rag_context,
            output_mode=output_mode,
            add_generation_prompt=True,
        )
        eos_ids = apply_vme11_chat_template(tokenizer)
    else:
        sys_text = system_prompt or (
            "Bạn là gia sư AI STEM tiếng Việt VME-1.0 (GDPT 2018). "
            "Trả lời chính xác, rõ ràng bằng tiếng Việt chuẩn, không chèn ký tự Hán tự."
        )
        full_prompt = f"### Hướng dẫn:\n{sys_text}\n\n### Câu hỏi:\n{prompt}\n\n### Trả lời:\n"
        eos_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []

    device = next(model.parameters()).device
    enc = tokenizer(full_prompt, return_tensors="pt").to(device)
    prompt_tokens = int(enc["input_ids"].shape[1])

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else tokenizer.eos_token_id),
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature

    if loop_mode == "pass1":
        gen_kwargs["num_loops"] = 1
        gen_kwargs["use_adaptive_gate"] = False
    elif loop_mode == "pass2":
        gen_kwargs["num_loops"] = 2
        gen_kwargs["use_adaptive_gate"] = False
    else:
        gen_kwargs["use_adaptive_gate"] = True

    kv_cache = None
    if turboquant_kv:
        kv_cache = TurboQuantDynamicCache(key_bits=3, value_bits=3, enable_qjl=True)
        gen_kwargs["past_key_values"] = kv_cache

    t0 = time.perf_counter()
    out_ids = model.generate(**enc, **gen_kwargs)
    elapsed_sec = time.perf_counter() - t0

    new_tokens = out_ids[0, prompt_tokens:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    if strip_rubric and output_mode == "tutor":
        text = strip_trailing_rubric_json(text)
    gen_token_count = int(new_tokens.shape[0])

    result: dict[str, Any] = {
        "text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": gen_token_count,
        "elapsed_sec": round(elapsed_sec, 3),
        "tokens_per_sec": round(gen_token_count / max(elapsed_sec, 1e-6), 2),
        "loop_mode": loop_mode,
        "turboquant_kv": turboquant_kv,
    }
    if kv_cache is not None and hasattr(kv_cache, "memory_stats"):
        result["kv_memory_stats"] = kv_cache.memory_stats()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Load and run VME-1.0 on 16 GB consumer GPUs (RTX 5060 / Colab T4).")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face repo ID or local release directory.")
    parser.add_argument("--variant", choices=list(VARIANT_SUBFOLDERS), default="4bit-nf4")
    parser.add_argument("--loop-mode", choices=["adaptive", "pass1", "pass2"], default="adaptive")
    parser.add_argument("--turboquant-kv", action="store_true", help="Enable Google Research TurboQuant 3-bit KV cache.")
    parser.add_argument("--dtype", default=None, help="Override compute dtype (bf16, fp16, fp32).")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--prompt", default="Giải phương trình bậc hai x^2 - 7x + 12 = 0 từng bước ngắn gọn.")
    args = parser.parse_args()

    model, tokenizer, variant_dir = load_vme_model(
        args.repo_id,
        variant=args.variant,
        explicit_dtype=args.dtype,
    )
    logger.info("Loaded variant from %s", variant_dir)
    res = generate_response(
        model,
        tokenizer,
        args.prompt,
        loop_mode=args.loop_mode,
        turboquant_kv=args.turboquant_kv,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
