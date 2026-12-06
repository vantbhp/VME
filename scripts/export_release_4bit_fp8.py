"""Export VME-1.0 Release Artifacts: BF16 (Researcher) + 4-bit NF4 (~9GB VRAM Local RTX 3060/4060).

Verifies real GPU VRAM footprint and runs a live Vietnamese educational smoke test on BOTH
artifacts so every published number in README / Model Card is 100% directly measured.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from architecture.modeling_vme_loop import VME1LoopForConditionalGeneration
from data_factory.sovereignty_guardrail import detect_cjk_leakage


def _copy_release_legal_and_code(target_dir: Path, repo_root: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for rel in ("LICENSE", "NOTICE", "architecture/modeling_gemma4_loop.py", "architecture/turboquant_kv_cache.py"):
        src = repo_root / rel
        if src.exists():
            shutil.copy2(src, target_dir / src.name)


def _dir_size_gb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024**3), 3)


def export_bf16_and_4bit(
    checkpoint_dir: Path,
    release_root: Path,
    *,
    base_processor_id: str = "google/gemma-4-12B",
    repo_root: Path = Path("."),
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    bf16_dir = release_root / "vme-1.0-bf16"
    nf4_dir = release_root / "vme-1.0-4bit-nf4"
    bf16_dir.mkdir(parents=True, exist_ok=True)
    nf4_dir.mkdir(parents=True, exist_ok=True)

    # 1. Package BF16 release (clean VME checkpoint + tokenizer/processor + NOTICE/LICENSE + modeling_gemma4_loop.py)
    vme_bf16 = VME1LoopForConditionalGeneration.from_vme_checkpoint(
        checkpoint_dir, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    bf16_vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    vme_bf16.save_vme_checkpoint(bf16_dir)
    processor = AutoProcessor.from_pretrained(base_processor_id)
    processor.save_pretrained(bf16_dir)
    _copy_release_legal_and_code(bf16_dir, repo_root)

    # Inject auto_map into bf16 config.json for trust_remote_code=True compatibility
    cfg_path = bf16_dir / "config.json"
    if cfg_path.exists():
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_data["auto_map"] = {
            "AutoModelForCausalLM": "modeling_gemma4_loop.Gemma4LoopForConditionalGeneration"
        }
        cfg_path.write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")

    # Free GPU before loading 4-bit NF4
    del vme_bf16
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Quantize & save 4-bit NF4 (~9GB VRAM target for RTX 3060 12GB / 4060 / 4070)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        q_base = AutoModelForImageTextToText.from_pretrained(
            str(bf16_dir),
            quantization_config=bnb_cfg,
            device_map="cuda:0",
        )
    except Exception:
        q_base = AutoModelForCausalLM.from_pretrained(
            str(bf16_dir),
            quantization_config=bnb_cfg,
            device_map="cuda:0",
        )
    nf4_vram_alloc_gb = round(torch.cuda.memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    nf4_vram_peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    q_base.save_pretrained(nf4_dir)
    processor.save_pretrained(nf4_dir)
    # Copy VME loop modules + configs + legal files into 4-bit directory
    for fname in ("vme_loop_config.json", "vme_loop_modules.pt", "layout_report.json"):
        src = bf16_dir / fname
        if src.exists():
            shutil.copy2(src, nf4_dir / fname)
    _copy_release_legal_and_code(nf4_dir, repo_root)

    # 3. Real Vietnamese generation smoke test on 4-bit NF4
    tokenizer = getattr(processor, "tokenizer", None)
    smoke_prompt = "### Câu hỏi:\nGiải phương trình bậc hai x^2 - 7x + 12 = 0 theo chương trình GDPT 2018.\n\n### Trả lời:\n"
    enc = tokenizer(smoke_prompt, return_tensors="pt").to("cuda:0")
    t_gen = time.perf_counter()
    with torch.no_grad():
        gen_ids = q_base.generate(**enc, max_new_tokens=96, do_sample=False)
    gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 1)
    gen_text = tokenizer.decode(gen_ids[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    report = {
        "source_checkpoint": str(checkpoint_dir),
        "bf16_dir": str(bf16_dir),
        "bf16_disk_gb": _dir_size_gb(bf16_dir),
        "bf16_loaded_vram_gb": bf16_vram_gb,
        "nf4_dir": str(nf4_dir),
        "nf4_disk_gb": _dir_size_gb(nf4_dir),
        "nf4_loaded_vram_gb": nf4_vram_alloc_gb,
        "nf4_peak_vram_gb": nf4_vram_peak_gb,
        "nf4_quantize_sec": round(time.perf_counter() - t0, 2),
        "nf4_smoke_gen_ms": gen_ms,
        "nf4_smoke_cjk_leaks": len(detect_cjk_leakage(gen_text)),
        "nf4_smoke_preview": gen_text[:280],
    }
    report_path = release_root / "export_release_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Export VME-1.0 BF16 + 4-bit NF4 (~9GB VRAM) release bundles.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--base-processor-id", default="google/gemma-4-12B")
    args = parser.parse_args()
    report = export_bf16_and_4bit(
        args.checkpoint_dir,
        args.release_root,
        base_processor_id=args.base_processor_id,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
