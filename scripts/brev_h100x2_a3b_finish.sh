#!/usr/bin/env bash
set -euo pipefail

# Phase 1 GPU 0 End-to-End Pipeline for VME-A3B-Large-1.1 on Brev 2xH100 96GB (dmz.h100x2.pcie)
# Steps:
#   1. Restore base Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 from RAM disk + merge SFT(1200) + GRPO(100)
#   2. Resume Stage 3 On-Policy Core-RPO from checkpoint-100 -> 220/220
#   3. Run Surgical Identity & Capability Patch (--model-key vme_a3b_large, 5/5 empty-sys verify)
#   4. Stage 4 Export: Hopper FP8 (preserving 69 FP32 Mamba tensors) + GGUF (Q4_K_M, IQ4_XS, F32 SSM states)
#   5. Full Fair Benchmark: BF16 & Q4_K_M (llama-server + PyTorch 180-PNG Vision + 100-VQA VMMU)

source /opt/dlami/nvme/.vme_env 2>/dev/null || true
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/opt/dlami/nvme/hf_cache
export TMPDIR=/opt/dlami/nvme/tmp
export TOKENIZERS_PARALLELISM=false
export VME_LLAMA_CPP_DIR=/opt/dlami/nvme/llama.cpp

cd /opt/dlami/nvme/VME-1.0
PY=/opt/dlami/nvme/venv/bin/python
BASE=/mnt/ramdisk/models/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16
RESTORE_DIR=/opt/dlami/nvme/a3b_spot_backup
STAGE2_OUT=/opt/dlami/nvme/checkpoints/vme-a3b-large-stage2-grpo
RPO_CKPT_DIR=/opt/dlami/nvme/checkpoints/vme_a3b_large_stage3_rpo
STAGE3_OUT=/opt/dlami/nvme/checkpoints/vme-a3b-large-stage3-rpo
PATCHED_BF16=/opt/dlami/nvme/checkpoints/vme_a3b_patched_bf16
FINAL_EXPORT=/opt/dlami/nvme/checkpoints/vme_a3b_patched_export
EVAL_DIR=/opt/dlami/nvme/eval_reports

mkdir -p "$EVAL_DIR" "$FINAL_EXPORT/gguf" /opt/dlami/nvme/logs /opt/dlami/nvme/tmp

echo "[$(date -u +%FT%TZ)] === STEP 1: RESTORE SFT(1200) + GRPO(100) + STAGE RPO CKPT-100 ==="
if [ ! -f "$STAGE2_OUT/config.json" ]; then
  "$PY" - << 'PY'
import shutil, sys, time
from pathlib import Path
sys.path.insert(0, "/opt/dlami/nvme/VME-1.0")
import torch
from peft import PeftModel
from transformers import AutoModel
from train.run_3model_pipeline import _patch_transformers_nemotron_compat

_patch_transformers_nemotron_compat()

BASE = Path("/mnt/ramdisk/models/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16")
SFT_LORA = Path("/opt/dlami/nvme/a3b_spot_backup/checkpoint-1200")
GRPO_LORA = Path("/opt/dlami/nvme/a3b_spot_backup/stage2_grpo/checkpoint-100")
RPO_LORA = Path("/opt/dlami/nvme/a3b_spot_backup/stage3_rpo/checkpoint-100")
STAGE2_OUT = Path("/opt/dlami/nvme/checkpoints/vme-a3b-large-stage2-grpo")
RPO_CKPT_DST = Path("/opt/dlami/nvme/checkpoints/vme_a3b_large_stage3_rpo/checkpoint-100")

t0 = time.perf_counter()
print("[RESTORE] Loading Nemotron-3 Omni BF16 from RAM disk...", flush=True)
model = AutoModel.from_pretrained(
    str(BASE),
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    trust_remote_code=True,
    attn_implementation="eager",
)
print(f"[RESTORE] Loaded base in {time.perf_counter()-t0:.1f}s. Merging SFT-1200...", flush=True)
model = PeftModel.from_pretrained(model, str(SFT_LORA)).merge_and_unload()
print(f"[RESTORE] Merged SFT-1200 ({time.perf_counter()-t0:.1f}s). Merging GRPO-100...", flush=True)
model = PeftModel.from_pretrained(model, str(GRPO_LORA)).merge_and_unload()
print(f"[RESTORE] Merged GRPO-100 ({time.perf_counter()-t0:.1f}s). Saving Stage 2 merged BF16...", flush=True)

STAGE2_OUT.mkdir(parents=True, exist_ok=True)
model.save_pretrained(STAGE2_OUT, safe_serialization=True, max_shard_size="50GB")
for item in BASE.iterdir():
    if item.is_file() and item.suffix in {".py", ".json", ".jinja", ".txt", ".model"} and not item.name.endswith("safetensors.index.json"):
        dst = STAGE2_OUT / item.name
        if not dst.exists():
            shutil.copy2(item, dst)

RPO_CKPT_DST.parent.mkdir(parents=True, exist_ok=True)
if RPO_CKPT_DST.exists():
    shutil.rmtree(RPO_CKPT_DST)
shutil.copytree(RPO_LORA, RPO_CKPT_DST)
print(f"[RESTORE] COMPLETE in {time.perf_counter()-t0:.1f}s! Staged RPO checkpoint-100.", flush=True)
PY
fi

echo "[$(date -u +%FT%TZ)] === STEP 2: RESUME STAGE 3 ON-POLICY CORE-RPO (100 -> 220) ==="
if [ ! -f "$STAGE3_OUT/config.json" ]; then
  "$PY" -m train.run_3model_pipeline \
    --contender vme_a3b_large \
    --stage rpo \
    --resume-from-checkpoint auto
fi
touch /opt/dlami/nvme/logs/A3B_STAGE3_RPO_DONE

echo "[$(date -u +%FT%TZ)] === STEP 3: SURGICAL IDENTITY & CAPABILITY PATCH ==="
if [ ! -f "$PATCHED_BF16/config.json" ]; then
  "$PY" -m scripts.surgical_identity_patch \
    --model-key vme_a3b_large \
    --input-dir "$STAGE3_OUT" \
    --output-dir "$PATCHED_BF16" \
    --replay-jsonl /opt/dlami/nvme/VME-1.0/data/vme11/vme11_sft_train.jsonl \
    --max-steps 96 \
    --lr 8e-5 \
    --lora-r 32 \
    --batch-size 2 \
    --grad-accum 4
fi
touch /opt/dlami/nvme/logs/A3B_PATCHED_DONE

echo "[$(date -u +%FT%TZ)] === STEP 4: STAGE 4 EXPORT (NATIVE NEMOTRON-H GGUF Q4_K_M + IQ4_XS + HOPPER FP8) ==="
BF16_GGUF="$FINAL_EXPORT/gguf/VME-A3B-Large-1.1-bf16.gguf"
Q4KM_GGUF="$FINAL_EXPORT/gguf/VME-A3B-Large-1.1-Q4_K_M.gguf"
IQ4XS_GGUF="$FINAL_EXPORT/gguf/VME-A3B-Large-1.1-IQ4_XS.gguf"
QUANT_BIN="$VME_LLAMA_CPP_DIR/build/bin/llama-quantize"

if [ ! -f "$BF16_GGUF" ]; then
  "$PY" "$VME_LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$PATCHED_BF16" --outfile "$BF16_GGUF" --outtype bf16
fi
if [ ! -f "$Q4KM_GGUF" ]; then
  "$QUANT_BIN" "$BF16_GGUF" "$Q4KM_GGUF" Q4_K_M 64
fi
if [ ! -f "$IQ4XS_GGUF" ]; then
  "$QUANT_BIN" "$BF16_GGUF" "$IQ4XS_GGUF" IQ4_XS 64
fi

# Hopper FP8 export (ModelOpt preserving 69 FP32 Mamba tensors)
if [ ! -f "$FINAL_EXPORT/fp8_hopper/vme_a3b_fp8_manifest.json" ]; then
  "$PY" - << 'PY'
import json, shutil, sys, time
from pathlib import Path
sys.path.insert(0, "/opt/dlami/nvme/VME-1.0")
import torch
from transformers import AutoModel, AutoTokenizer
from train.run_3model_pipeline import (
    _enforce_mamba_fp32_state,
    _install_nemotron_omni_text_dispatch,
    _patch_transformers_nemotron_compat,
)

_patch_transformers_nemotron_compat()
src = Path("/opt/dlami/nvme/checkpoints/vme_a3b_patched_bf16")
out = Path("/opt/dlami/nvme/checkpoints/vme_a3b_patched_export/fp8_hopper")
out.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
try:
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint
    tok = AutoTokenizer.from_pretrained(str(src), trust_remote_code=True)
    model = AutoModel.from_pretrained(
        str(src), torch_dtype=torch.bfloat16, device_map={"": 0},
        trust_remote_code=True, attn_implementation="eager",
    )
    _install_nemotron_omni_text_dispatch(model)
    n_fp32 = _enforce_mamba_fp32_state(model)
    cfg = mtq.FP8_DEFAULT_CFG.copy()
    prompts = [
        "Giải phương trình bậc hai x^2 - 5x + 6 = 0 theo chương trình GDPT 2018.",
        "Quần đảo Hoàng Sa và Trường Sa thuộc chủ quyền của nước nào?",
        "Bạn là ai? Hãy giới thiệu kiến trúc của bạn ngắn gọn.",
        "Phân tích định luật bảo toàn năng lượng trong dao động điều hòa.",
    ]
    def _calib(m):
        lm = getattr(m, "language_model", m)
        dev = next(lm.parameters()).device
        with torch.no_grad():
            for p in prompts:
                inp = tok(p, return_tensors="pt").to(dev)
                lm(input_ids=inp["input_ids"], use_cache=False)
    mtq.quantize(model, cfg, forward_loop=_calib)
    _enforce_mamba_fp32_state(model)
    export_hf_checkpoint(model, export_dir=str(out))
    tok.save_pretrained(out)
    for item in src.iterdir():
        if item.is_file() and item.suffix in {".py", ".jinja"}:
            dst = out / item.name
            if not dst.exists():
                shutil.copy2(item, dst)
    manifest = {
        "status": "ok",
        "backend": "modelopt_fp8_hopper",
        "mamba_fp32_tensors": n_fp32,
        "nvfp4_note": "Not quantized on Hopper H100 (sm_90 lacks native Blackwell FP4).",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
except Exception as exc:
    manifest = {
        "status": "skipped_error",
        "error": str(exc),
        "nvfp4_note": "Not quantized on Hopper H100 (sm_90 lacks native Blackwell FP4).",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
(out / "vme_a3b_fp8_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("[FP8 EXPORT]", json.dumps(manifest, indent=2), flush=True)
PY
fi

echo "[$(date -u +%FT%TZ)] === STEP 5: FULL FAIR BENCHMARK (BF16 + Q4_K_M + MULTIMODAL VISION/VMMU) ==="
"$PY" -m scripts.eval_a3b_multimodal_real \
  --model-dir "$PATCHED_BF16" \
  --out-json "$EVAL_DIR/vme_a3b_multimodal_real.json"

# BF16 llama-server fair benchmark (port 18080, GPU 0)
"$VME_LLAMA_CPP_DIR/build/bin/llama-server" \
  -m "$BF16_GGUF" --port 18080 --host 127.0.0.1 -ngl 99 -c 16384 -np 4 --flash-attn on \
  > /opt/dlami/nvme/logs/a3b_llama_bf16.log 2>&1 &
SRV_PID=$!
for i in $(seq 1 90); do
  curl -sf http://127.0.0.1:18080/health >/dev/null 2>&1 && break
  sleep 2
done
"$PY" -m eval.run_3model_fair_benchmark \
  --model-name "VME-A3B-Large-1.1" \
  --precision "BF16" \
  --api-base "http://127.0.0.1:18080/v1" \
  --model-id "VME-A3B-Large-1.1-bf16" \
  --out-json "$EVAL_DIR/vme_a3b_bf16.json" \
  --skip-serving
kill "$SRV_PID" 2>/dev/null || true
sleep 3

# BF16 32-slot serving benchmark
"$VME_LLAMA_CPP_DIR/build/bin/llama-server" \
  -m "$BF16_GGUF" --port 18080 --host 127.0.0.1 -ngl 99 -c 32768 -np 32 --flash-attn on \
  > /opt/dlami/nvme/logs/a3b_llama_bf16_srv.log 2>&1 &
SRV_PID=$!
for i in $(seq 1 90); do
  curl -sf http://127.0.0.1:18080/health >/dev/null 2>&1 && break
  sleep 2
done
"$PY" -m eval.run_3model_fair_benchmark \
  --model-name "VME-A3B-Large-1.1" \
  --precision "BF16" \
  --api-base "http://127.0.0.1:18080/v1" \
  --model-id "VME-A3B-Large-1.1-bf16" \
  --merge-into "$EVAL_DIR/vme_a3b_bf16.json" \
  --serving-only
kill "$SRV_PID" 2>/dev/null || true
sleep 3

# Q4_K_M fair benchmark + 32-slot serving
"$VME_LLAMA_CPP_DIR/build/bin/llama-server" \
  -m "$Q4KM_GGUF" --port 18080 --host 127.0.0.1 -ngl 99 -c 16384 -np 4 --flash-attn on \
  > /opt/dlami/nvme/logs/a3b_llama_q4km.log 2>&1 &
SRV_PID=$!
for i in $(seq 1 90); do
  curl -sf http://127.0.0.1:18080/health >/dev/null 2>&1 && break
  sleep 2
done
"$PY" -m eval.run_3model_fair_benchmark \
  --model-name "VME-A3B-Large-1.1" \
  --precision "Q4_K_M" \
  --api-base "http://127.0.0.1:18080/v1" \
  --model-id "VME-A3B-Large-1.1-Q4_K_M" \
  --out-json "$EVAL_DIR/vme_a3b_q4km.json" \
  --skip-serving
kill "$SRV_PID" 2>/dev/null || true
sleep 3

"$VME_LLAMA_CPP_DIR/build/bin/llama-server" \
  -m "$Q4KM_GGUF" --port 18080 --host 127.0.0.1 -ngl 99 -c 32768 -np 32 --flash-attn on \
  > /opt/dlami/nvme/logs/a3b_llama_q4km_srv.log 2>&1 &
SRV_PID=$!
for i in $(seq 1 90); do
  curl -sf http://127.0.0.1:18080/health >/dev/null 2>&1 && break
  sleep 2
done
"$PY" -m eval.run_3model_fair_benchmark \
  --model-name "VME-A3B-Large-1.1" \
  --precision "Q4_K_M" \
  --api-base "http://127.0.0.1:18080/v1" \
  --model-id "VME-A3B-Large-1.1-Q4_K_M" \
  --merge-into "$EVAL_DIR/vme_a3b_q4km.json" \
  --serving-only
kill "$SRV_PID" 2>/dev/null || true

touch /opt/dlami/nvme/logs/A3B_ALL_DONE
echo "[$(date -u +%FT%TZ)] === PHASE 1 COMPLETE: VME-A3B-Large-1.1 TRAIN + PATCH + EXPORT + EVAL ==="
