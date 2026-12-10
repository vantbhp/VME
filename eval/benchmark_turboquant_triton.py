#!/usr/bin/env python3
"""Controlled GPU Benchmark: Fused Triton TurboQuant vs Pure-PyTorch TurboQuant across ALL 4 Models.

Measures:
  1. Kernel-level exactness & speedup across all 4 model geometries on CUDA:
     - VME-1.1 (12B Looped Gemma-4: head_dim=256 sliding & 512 global)
     - VME-LTF-Large-1.1 (24B Looped Magistral: head_dim=128)
     - VME-A3B-Large-1.1 (30B-A3B Hybrid Mamba-MoE: head_dim=128 attention layers; Mamba SSM stays F32)
     - QVăn-30B (Qwen3.8-27B Hybrid Linear/Full: head_dim=256 16 Full-Attention layers; 48 Linear intact)
  2. End-to-end real model generation benchmark (`BF16` vs `TurboQuant-PyTorch` vs `TurboQuant-Fused-Triton`)
     for any subset of models passed via `--models` (e.g., `vme11`, `vme_ltf`, `vme_a3b`, `qvan`).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from architecture.turboquant_kv_cache import TurboQuantCodec, TurboQuantDynamicCache
from architecture.turboquant_triton import is_triton_turboquant_available


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_kernel_geometry(
    name: str,
    *,
    num_kv_heads: int,
    head_dim: int,
    seq_lens: tuple[int, ...] = (256, 1024, 4096),
    bits: int = 3,
    iters: int = 30,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key_pt = TurboQuantCodec(bits=bits, use_qjl=True, seed=2026, use_triton=False)
    key_tr = TurboQuantCodec(bits=bits, use_qjl=True, seed=2026, use_triton=True)
    val_pt = TurboQuantCodec(bits=bits, use_qjl=False, seed=12033, use_triton=False)
    val_tr = TurboQuantCodec(bits=bits, use_qjl=False, seed=12033, use_triton=True)

    results_by_seq: dict[str, Any] = {}
    for seq_len in seq_lens:
        torch.manual_seed(42 + seq_len)
        k = torch.randn((1, num_kv_heads, seq_len, head_dim), device=device, dtype=torch.bfloat16)
        v = torch.randn((1, num_kv_heads, seq_len, head_dim), device=device, dtype=torch.bfloat16)
        q = torch.randn((1, num_kv_heads, 1, head_dim), device=device, dtype=torch.bfloat16)

        # Warmup & exact parity check
        bk_pt = key_pt.quantize(k, layer_idx=0)
        bk_tr = key_tr.quantize(k, layer_idx=0)
        dk_pt = key_pt.dequantize(bk_pt, layer_idx=0)
        dk_tr = key_tr.dequantize(bk_tr, layer_idx=0)

        bv_pt = val_pt.quantize(v, layer_idx=0)
        bv_tr = val_tr.quantize(v, layer_idx=0)
        dv_pt = val_pt.dequantize(bv_pt, layer_idx=0)
        dv_tr = val_tr.dequantize(bv_tr, layer_idx=0)

        # Cross-format parity: decode PyTorch-packed block with Triton kernel
        dk_cross = key_tr.dequantize(bk_pt, layer_idx=0)
        dv_cross = val_tr.dequantize(bv_pt, layer_idx=0)
        cross_k_max_diff = float((dk_pt.float() - dk_cross.float()).abs().max().item())
        cross_v_max_diff = float((dv_pt.float() - dv_cross.float()).abs().max().item())

        # Unbiased inner-product <q, k_hat> cosine similarity
        ip_true = torch.matmul(q.float(), k.float().transpose(-1, -2)).squeeze()
        ip_tr = torch.matmul(q.float(), dk_tr.float().transpose(-1, -2)).squeeze()
        ip_cos = float(torch.nn.functional.cosine_similarity(ip_true.flatten(), ip_tr.flatten(), dim=0).item())
        comp_ratio = round((bk_tr.bf16_equivalent_bytes() + bv_tr.bf16_equivalent_bytes()) / max(1, bk_tr.nbytes() + bv_tr.nbytes()), 3)

        # Decode-step timing (quantize 1 new KV token + dequantize full [1, H, seq_len, D] KV)
        k1 = k[:, :, -1:, :].contiguous()
        v1 = v[:, :, -1:, :].contiguous()

        # PyTorch timing
        for _ in range(5):
            _ = key_pt.quantize(k1, layer_idx=0)
            _ = key_pt.dequantize(bk_pt, layer_idx=0)
            _ = val_pt.quantize(v1, layer_idx=0)
            _ = val_pt.dequantize(bv_pt, layer_idx=0)
        _sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = key_pt.quantize(k1, layer_idx=0)
            _ = key_pt.dequantize(bk_pt, layer_idx=0)
            _ = val_pt.quantize(v1, layer_idx=0)
            _ = val_pt.dequantize(bv_pt, layer_idx=0)
        _sync()
        pt_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # Fused Triton timing
        for _ in range(5):
            _ = key_tr.quantize(k1, layer_idx=0)
            _ = key_tr.dequantize(bk_tr, layer_idx=0)
            _ = val_tr.quantize(v1, layer_idx=0)
            _ = val_tr.dequantize(bv_tr, layer_idx=0)
        _sync()
        t1 = time.perf_counter()
        for _ in range(iters):
            _ = key_tr.quantize(k1, layer_idx=0)
            _ = key_tr.dequantize(bk_tr, layer_idx=0)
            _ = val_tr.quantize(v1, layer_idx=0)
            _ = val_tr.dequantize(bv_tr, layer_idx=0)
        _sync()
        tr_ms = (time.perf_counter() - t1) * 1000.0 / iters

        results_by_seq[str(seq_len)] = {
            "pytorch_step_ms": round(pt_ms, 4),
            "triton_step_ms": round(tr_ms, 4),
            "speedup_x": round(pt_ms / max(tr_ms, 1e-6), 2),
            "kv_compression_ratio": comp_ratio,
            "cross_decode_k_max_abs_diff": round(cross_k_max_diff, 5),
            "cross_decode_v_max_abs_diff": round(cross_v_max_diff, 5),
            "inner_product_cosine": round(ip_cos, 5),
        }
    return {
        "geometry": name,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "bits": bits,
        "by_seq_len": results_by_seq,
    }


def benchmark_e2e_vme_model(
    label: str,
    model_id: str,
    *,
    kind: str,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """End-to-end 128-token generation benchmark: BF16 vs PyTorch TurboQuant vs Fused Triton TurboQuant."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    prompt = "Giải phương trình bậc hai x^2 - 7x + 12 = 0 và tính tổng bình phương hai nghiệm bằng tiếng Việt."
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if kind == "gemma4_loop":
        from architecture.modeling_vme_loop import VME1LoopForConditionalGeneration

        model = VME1LoopForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
        )
    elif kind == "mistral_loop":
        from architecture.looped_dense_mistral import LoopedDenseConfig, LoopedDenseForConditionalGeneration

        base = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
        cfg_path = Path(model_id) / "vme_looped_dense_config.json"
        cfg = LoopedDenseConfig.from_json(cfg_path) if cfg_path.is_file() else LoopedDenseConfig()
        model = LoopedDenseForConditionalGeneration(base, cfg)
        if (Path(model_id) / "vme_loop_modules.pt").is_file():
            model.load_loop_modules(model_id)
    elif kind == "qwen38_hybrid":
        model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)

    model.eval()
    msgs = [{"role": "user", "content": prompt}]
    if getattr(tok, "chat_template", None):
        p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    elif kind == "mistral_loop":
        p_str = f"<s>[INST] {prompt} [/INST]"
    else:
        p_str = prompt
    inp = tok(p_str, return_tensors="pt").to("cuda:0")
    in_len = int(inp["input_ids"].shape[1])

    out_stats: dict[str, Any] = {"model": label, "model_id": model_id, "kind": kind, "modes": {}}

    def _run_mode(mode_name: str, gen_kwargs: dict[str, Any]) -> dict[str, Any]:
        torch.cuda.reset_peak_memory_stats()
        _sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min(64, max_new_tokens),
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                **gen_kwargs,
            )
        _sync()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_gen = int(gen.shape[1] - in_len)
        txt = tok.decode(gen[0][in_len:], skip_special_tokens=True)
        cjk = sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff")
        kv_summary = None
        if "past_key_values" in gen_kwargs:
            pkv = gen_kwargs["past_key_values"]
            if hasattr(pkv, "memory_stats"):
                kv_summary = pkv.memory_stats()
            elif hasattr(pkv, "compression_summary"):
                kv_summary = pkv.compression_summary()
        return {
            "gen_tokens": n_gen,
            "latency_ms": round(dt_ms, 1),
            "tok_per_s": round(n_gen / max(dt_ms / 1000.0, 1e-6), 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
            "cjk_leaks": cjk,
            "kv_summary": kv_summary,
            "preview": txt[:140],
        }

    # Warmup 4 tokens to avoid cold CUDA/cuBLAS init skewing BF16 baseline
    with torch.no_grad():
        _ = model.generate(**inp, max_new_tokens=4, do_sample=False, pad_token_id=tok.eos_token_id)
    _sync()

    # 1. Baseline BF16
    out_stats["modes"]["bf16"] = _run_mode("bf16", {})

    # 2. Pure-PyTorch TurboQuant vs Fused Triton TurboQuant (VME-1.1, VME-LTF-Large-1.1, & QVăn-30B 16 Full-Attn)
    if kind in ("gemma4_loop", "mistral_loop", "qwen38_hybrid"):
        if kind == "gemma4_loop":
            cache_pt = model.create_kv_cache(use_turboquant=True, key_bits=3, value_bits=3, use_triton=False)
            cache_tr = model.create_kv_cache(use_turboquant=True, key_bits=3, value_bits=3, use_triton=True)
        else:
            base_obj = getattr(model, "base_model", model)
            base_cfg = getattr(base_obj, "config", None)
            tcfg = getattr(base_cfg, "text_config", base_cfg) if base_cfg is not None else None
            cache_pt = TurboQuantDynamicCache(config=tcfg, key_bits=3, value_bits=3, use_triton=False)
            cache_tr = TurboQuantDynamicCache(config=tcfg, key_bits=3, value_bits=3, use_triton=True)
        out_stats["modes"]["turboquant_pytorch"] = _run_mode("turboquant_pytorch", {"past_key_values": cache_pt})
        out_stats["modes"]["turboquant_triton"] = _run_mode("turboquant_triton", {"past_key_values": cache_tr})
        pt_ms = out_stats["modes"]["turboquant_pytorch"]["latency_ms"]
        tr_ms = out_stats["modes"]["turboquant_triton"]["latency_ms"]
        out_stats["e2e_triton_speedup_vs_pytorch_x"] = round(pt_ms / max(tr_ms, 1e-6), 2)

    del model
    torch.cuda.empty_cache()
    return out_stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Fused Triton TurboQuant across VME-1.1 family & QVăn-30B.")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--vme11-path", default="")
    ap.add_argument("--vme-ltf-path", default="")
    ap.add_argument("--vme-a3b-path", default="")
    ap.add_argument("--qvan-path", default="")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()

    report: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "triton_available": is_triton_turboquant_available(),
        "kernel_geometries": [],
        "e2e_models": [],
    }

    geoms = [
        ("VME-1.1 (Gemma-4 sliding, D=256)", 8, 256),
        ("VME-1.1 (Gemma-4 global, D=512)", 8, 512),
        ("VME-LTF-Large-1.1 (Magistral-24B, D=128)", 8, 128),
        ("VME-A3B-Large-1.1 (Nemotron-3 Attn, D=128)", 4, 128),
        ("QVăn-30B (Qwen3.8-27B 16 Full-Attn, D=256)", 4, 256),
    ]
    for gname, nh, hd in geoms:
        res = benchmark_kernel_geometry(gname, num_kv_heads=nh, head_dim=hd)
        report["kernel_geometries"].append(res)
        print(f"[KERNEL] {gname}: {json.dumps(res['by_seq_len'])}", flush=True)

    for label, path, kind in [
        ("VME-1.1", args.vme11_path, "gemma4_loop"),
        ("VME-LTF-Large-1.1", args.vme_ltf_path, "mistral_loop"),
        ("QVăn-30B", args.qvan_path, "qwen38_hybrid"),
        ("VME-A3B-Large-1.1", args.vme_a3b_path, "nemotron_hybrid"),
    ]:
        if not path:
            continue
        try:
            r = benchmark_e2e_vme_model(label, path, kind=kind, max_new_tokens=args.max_new_tokens)
            report["e2e_models"].append(r)
            print(f"[E2E {label}]", json.dumps(r, ensure_ascii=False), flush=True)
        except Exception as exc:
            err = {"model": label, "model_id": path, "kind": kind, "error": f"{type(exc).__name__}: {exc}"}
            report["e2e_models"].append(err)
            print(f"[E2E {label} ERROR]", json.dumps(err, ensure_ascii=False), flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Triton TurboQuant benchmark -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
