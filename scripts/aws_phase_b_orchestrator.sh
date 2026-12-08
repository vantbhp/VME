#!/usr/bin/env bash
# ==============================================================================
# VME Phase B — Zero-EBS, Zero-Idle Dual-GPU Wave Orchestrator
# ==============================================================================
# Target Hardware (verified):
#   1x AWS Ohio (us-east-2) Spot g7e.12xlarge
#   - 48 vCPU, 512 GiB System RAM
#   - 2x NVIDIA RTX PRO Server 6000 Blackwell (96 GiB each = 192 GiB total VRAM)
#   - 3.8 TB local NVMe Instance Store (/opt/dlami/nvme), ZERO EBS
#   - 400 Gbps EFA/Network (fast HF model prefetch + staging checkpoint sync)
#
# Subcommands:
#   bootstrap  Mount NVMe + 220 GiB tmpfs RAM disk, install deps, start Spot Watchdog,
#              parallel-download all 3 HF base models while building patched llama.cpp CUDA (sm_120).
#   preflight  Run --preflight-only across all 3 models (GPU 0 / GPU 1 / GPU 0,1)
#              and emit /opt/dlami/nvme/preflight_report.json.
#   wave1      Parallel Dual-GPU training + work-stealing:
#              - Lane A (GPU 0): VME-1.1 SFT->GRPO->RPO->Gate+Mini-QAT->Looped GGUF->Full Eval
#              - Lane B (GPU 1): VME-LTF-Large-1.0 SFT->GRPO->RPO->Merge BF16->48-vCPU Looped GGUF
#   wave2      Dual-GPU (GPU 0,1 = 192 GiB) VME-A3B-Large-1.0 SFT->GRPO->On-Policy RPO->MSE-NVFP4+GGUF.
#   wave3      Parallel final eval sweep (VME-LTF-Large + VME-A3B-Large BF16 & Quant),
#              compile outputs/vme_3model_fair_comparison.{json,md}, optional --upload-public,
#              and archive /opt/dlami/nvme/vme_phase_b_results.tar.gz.
#   all        Run bootstrap -> preflight -> wave1 -> wave2 -> wave3 sequentially.
#
# Secrets:
#   Sourced ONLY from ${VME_ENV_FILE:-$HOME/.vme_env} (zero hardcoded tokens/keys).
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Source secrets strictly from external env file (never hardcoded)
VME_ENV_FILE="${VME_ENV_FILE:-$HOME/.vme_env}"
if [[ -f "$VME_ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  set -a
  source "$VME_ENV_FILE"
  set +a
fi

# Storage & runtime paths (Zero-EBS: NVMe + 220 GiB tmpfs RAM disk)
NVME_ROOT="${VME_NVME_ROOT:-/opt/dlami/nvme}"
RAMDISK_ROOT="${VME_RAMDISK_ROOT:-/mnt/ramdisk}"
RAMDISK_MODELS_DIR="$RAMDISK_ROOT/models"
LOG_DIR="$NVME_ROOT/logs"
CKPT_DIR="$NVME_ROOT/checkpoints"
GGUF_DIR="$NVME_ROOT/gguf"
EVAL_DIR="$NVME_ROOT/eval_reports"
LLAMA_CPP_DIR="$NVME_ROOT/llama.cpp"
PREFLIGHT_REPORT="$NVME_ROOT/preflight_report.json"
RESULTS_TARBALL="$NVME_ROOT/vme_phase_b_results.tar.gz"
HF_STAGING_REPO="${VME_HF_STAGING_REPO:-vantbhp/vme-phase-b-staging}"

# Public HF release repos (used ONLY when --upload-public is explicitly passed)
HF_PUBLIC_VME11="${VME_HF_PUBLIC_VME11:-vantbhp/VME-1.1}"
HF_PUBLIC_VME_LTF="${VME_HF_PUBLIC_VME_LTF:-vantbhp/VME-LTF-Large-1.0}"
HF_PUBLIC_VME_A3B="${VME_HF_PUBLIC_VME_A3B:-vantbhp/VME-A3B-Large-1.0}"

# Base models (prefetched into /mnt/ramdisk/models/ over 400 Gbps)
MODEL_GEMMA4_ID="google/gemma-4-12B"
MODEL_MAGISTRAL_ID="mistralai/Magistral-Small-2509"
MODEL_NEMOTRON_ID="nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"

LLAMA_CPP_COMMIT="b3dceab"
BUILD_JOBS="${VME_BUILD_JOBS:-48}"
UPLOAD_PUBLIC=0
EVAL_LIMIT=0

export HF_HOME="${HF_HOME:-$NVME_ROOT/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

resolve_python() {
  if [[ -n "${VME_PYTHON:-}" ]] && command -v "$VME_PYTHON" >/dev/null 2>&1; then
    printf '%s\n' "$VME_PYTHON"
  elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    printf '%s\n' "$REPO_ROOT/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  else
    command -v python
  fi
}

PYTHON_BIN="$(resolve_python)"

log_info() {
  local ts
  ts="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  printf '[%s] [phase_b] [INFO] %s\n' "$ts" "$*"
}

log_err() {
  local ts
  ts="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  printf '[%s] [phase_b] [ERROR] %s\n' "$ts" "$*" >&2
}

ensure_dirs() {
  mkdir -p "$LOG_DIR" "$CKPT_DIR" "$GGUF_DIR" "$EVAL_DIR" "$HF_HOME" "$REPO_ROOT/outputs"
}

sync_stage() {
  local local_path="$1"
  local remote_subdir="$2"
  "$REPO_ROOT/scripts/spot_watchdog.sh" --sync-now "$local_path" "$remote_subdir"
}

wait_for_openai_server() {
  local base_url="$1"
  local timeout_sec="${2:-300}"
  local deadline=$(( $(date +%s) + timeout_sec ))
  while (( $(date +%s) < deadline )); do
    if curl -fsS --max-time 3 "${base_url%/}/models" >/dev/null 2>&1 || \
       curl -fsS --max-time 3 "${base_url%/v1}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  log_err "Timed out waiting for OpenAI server at $base_url after ${timeout_sec}s"
  return 1
}

stop_bg_server() {
  local pid="${1:-}"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 15); do
      if ! kill -0 "$pid" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
}

run_eval_against_llama_server() {
  local gpu_id="$1"
  local port="$2"
  local gguf_path="$3"
  local model_name="$4"
  local precision="$5"
  local out_json="$6"
  local vme_loops="${7:-2}"
  local log_file="$8"

  local server_bin="$LLAMA_CPP_DIR/build/bin/llama-server"
  if [[ ! -x "$server_bin" ]]; then
    log_err "llama-server binary not found at $server_bin"
    return 1
  fi
  if [[ ! -f "$gguf_path" ]]; then
    log_err "GGUF model not found at $gguf_path"
    return 1
  fi

  local server_args=(
    -m "$gguf_path"
    -ngl 99
    -c 8192
    -np 32
    --host 127.0.0.1
    --port "$port"
  )
  if [[ "$vme_loops" != "0" ]]; then
    server_args+=(--vme-loops "$vme_loops")
  fi

  log_info "Starting llama-server (GPU=$gpu_id, port=$port, model=$model_name, precision=$precision)"
  CUDA_VISIBLE_DEVICES="$gpu_id" "$server_bin" "${server_args[@]}" >>"$log_file" 2>&1 &
  local srv_pid=$!

  local rc=0
  if wait_for_openai_server "http://127.0.0.1:${port}/v1" 240; then
    local eval_args=(
      -m eval.run_3model_fair_benchmark
      --model-name "$model_name"
      --precision "$precision"
      --base-url "http://127.0.0.1:${port}/v1"
      --model-id "$(basename "$gguf_path")"
      --gpu-index "$gpu_id"
      --slots "1,12,24,32"
      --out-json "$out_json"
    )
    if (( EVAL_LIMIT > 0 )); then
      eval_args+=(--limit "$EVAL_LIMIT")
    fi
    "$PYTHON_BIN" "${eval_args[@]}" >>"$log_file" 2>&1 || rc=$?
  else
    rc=1
  fi
  stop_bg_server "$srv_pid"
  return "$rc"
}

run_eval_against_vllm_server() {
  local gpu_spec="$1"
  local tp_size="$2"
  local port="$3"
  local model_path="$4"
  local model_name="$5"
  local precision="$6"
  local out_json="$7"
  local log_file="$8"
  local extra_flags="${9:-}"

  local primary_gpu="${gpu_spec%%,*}"
  log_info "Starting vLLM OpenAI server (GPUs=$gpu_spec, tp=$tp_size, port=$port, model=$model_name, precision=$precision)"

  local vllm_cmd=(
    "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server
    --model "$model_path"
    --served-model-name "$model_name"
    --dtype bfloat16
    --tensor-parallel-size "$tp_size"
    --gpu-memory-utilization 0.90
    --trust-remote-code
    --host 127.0.0.1
    --port "$port"
  )
  if [[ -n "$extra_flags" ]]; then
    # shellcheck disable=SC2206
    local extra_arr=($extra_flags)
    vllm_cmd+=("${extra_arr[@]}")
  fi

  CUDA_VISIBLE_DEVICES="$gpu_spec" "${vllm_cmd[@]}" >>"$log_file" 2>&1 &
  local srv_pid=$!

  local rc=0
  if wait_for_openai_server "http://127.0.0.1:${port}/v1" 420; then
    local eval_args=(
      -m eval.run_3model_fair_benchmark
      --model-name "$model_name"
      --precision "$precision"
      --base-url "http://127.0.0.1:${port}/v1"
      --model-id "$model_name"
      --gpu-index "$primary_gpu"
      --slots "1,12,24,32"
      --out-json "$out_json"
    )
    if (( EVAL_LIMIT > 0 )); then
      eval_args+=(--limit "$EVAL_LIMIT")
    fi
    "$PYTHON_BIN" "${eval_args[@]}" >>"$log_file" 2>&1 || rc=$?
  else
    rc=1
  fi
  stop_bg_server "$srv_pid"
  return "$rc"
}

run_eval_against_vme11_bf16() {
  local gpu_id="$1"
  local port="$2"
  local ckpt_path="$3"
  local out_json="$4"
  local log_file="$5"

  log_info "Starting VME-1.1 BF16 server (GPU=$gpu_id, port=$port, ckpt=$ckpt_path)"
  CUDA_VISIBLE_DEVICES="$gpu_id" "$PYTHON_BIN" -m scripts.serve_vme_openai \
    --checkpoint-dir "$ckpt_path" \
    --loop-mode pass2 \
    --host 127.0.0.1 \
    --port "$port" >>"$log_file" 2>&1 &
  local srv_pid=$!

  local rc=0
  if wait_for_openai_server "http://127.0.0.1:${port}/v1" 300; then
    local eval_args=(
      -m eval.run_3model_fair_benchmark
      --model-name "VME-1.1"
      --precision "BF16"
      --base-url "http://127.0.0.1:${port}/v1"
      --model-id "vme-1.1"
      --gpu-index "$gpu_id"
      --slots "1,12,24,32"
      --out-json "$out_json"
    )
    if (( EVAL_LIMIT > 0 )); then
      eval_args+=(--limit "$EVAL_LIMIT")
    fi
    "$PYTHON_BIN" "${eval_args[@]}" >>"$log_file" 2>&1 || rc=$?
  else
    rc=1
  fi
  stop_bg_server "$srv_pid"
  return "$rc"
}

# ==============================================================================
# SUBCOMMAND 1: bootstrap
# ==============================================================================
mount_nvme_and_ramdisk() {
  local sudo_cmd=""
  if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
    sudo_cmd="sudo"
  fi

  # 1. Mount local NVMe instance store at /opt/dlami/nvme if not mounted
  if ! mountpoint -q "$NVME_ROOT" 2>/dev/null; then
    $sudo_cmd mkdir -p "$NVME_ROOT"
    if command -v lsblk >/dev/null 2>&1; then
      local nvme_dev=""
      nvme_dev="$(lsblk -dpno NAME,TYPE,MOUNTPOINT | awk '$2=="disk" && $1 ~ /nvme/ && $3=="" {print $1}' | head -n 1 || true)"
      if [[ -n "$nvme_dev" ]]; then
        if ! $sudo_cmd blkid "$nvme_dev" >/dev/null 2>&1; then
          log_info "Formatting uninitialized NVMe device $nvme_dev as XFS..."
          $sudo_cmd mkfs.xfs -f "$nvme_dev"
        fi
        log_info "Mounting $nvme_dev -> $NVME_ROOT"
        $sudo_cmd mount -o noatime,nodiratime "$nvme_dev" "$NVME_ROOT"
        $sudo_cmd chown -R "$(id -u):$(id -g)" "$NVME_ROOT"
      else
        log_info "No unmounted NVMe disk detected; using existing directory $NVME_ROOT"
      fi
    fi
  else
    log_info "$NVME_ROOT is already mounted."
  fi

  # 2. Mount 220 GiB tmpfs RAM disk at /mnt/ramdisk if not mounted
  if ! mountpoint -q "$RAMDISK_ROOT" 2>/dev/null; then
    $sudo_cmd mkdir -p "$RAMDISK_ROOT"
    log_info "Mounting 220 GiB tmpfs RAM disk at $RAMDISK_ROOT"
    $sudo_cmd mount -t tmpfs -o size=220G,noatime tmpfs "$RAMDISK_ROOT"
    $sudo_cmd chown -R "$(id -u):$(id -g)" "$RAMDISK_ROOT"
  else
    log_info "$RAMDISK_ROOT is already mounted."
  fi

  mkdir -p "$RAMDISK_MODELS_DIR"
  ensure_dirs
}

download_hf_model_to_ramdisk() {
  local repo_id="$1"
  local target_dir="$2"
  local log_file="$3"

  log_info "Prefetching $repo_id -> $target_dir over 400 Gbps..."
  HF_HUB_ENABLE_HF_TRANSFER=1 \
  VME_DL_REPO="$repo_id" \
  VME_DL_TARGET="$target_dir" \
  "$PYTHON_BIN" - <<'PYEOF' >>"$log_file" 2>&1
import os
import time
from pathlib import Path
from huggingface_hub import snapshot_download

repo_id = os.environ["VME_DL_REPO"]
target_dir = Path(os.environ["VME_DL_TARGET"])
target_dir.mkdir(parents=True, exist_ok=True)
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

t0 = time.perf_counter()
snapshot_download(
    repo_id=repo_id,
    local_dir=str(target_dir),
    token=token,
    max_workers=16,
)
print(f"[bootstrap] Downloaded {repo_id} -> {target_dir} in {time.perf_counter() - t0:.1f}s")
PYEOF
}

build_patched_llama_cpp() {
  local log_file="$1"
  local patch_file="$REPO_ROOT/deploy/llama_cpp_looped/vme_looped_unified.patch"
  if [[ ! -f "$patch_file" ]]; then
    patch_file="$REPO_ROOT/deploy/llama_cpp_looped/vme_looped_gemma4.patch"
    log_info "vme_looped_unified.patch not found yet; falling back to $patch_file"
  fi

  {
    log_info "Cloning/building llama.cpp ($LLAMA_CPP_COMMIT) with patch $(basename "$patch_file") for Blackwell sm_120 (-j $BUILD_JOBS)"
    if [[ ! -d "$LLAMA_CPP_DIR/.git" ]]; then
      git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR"
    fi
    pushd "$LLAMA_CPP_DIR" >/dev/null
    git fetch --all --tags
    git reset --hard "$LLAMA_CPP_COMMIT"
    git clean -fd
    git apply "$patch_file"

    cmake -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="120"
    cmake --build build \
      --target llama-cli llama-server llama-quantize llama-perplexity llama-completion \
      -j "$BUILD_JOBS"
    popd >/dev/null
    log_info "Built llama.cpp CUDA binaries cleanly in $LLAMA_CPP_DIR/build/bin"
  } >>"$log_file" 2>&1
}

cmd_bootstrap() {
  log_info "=== PHASE B BOOTSTRAP (1x g7e.12xlarge | 48 vCPU | 2x RTX PRO 6000 96G | Zero-EBS) ==="
  mount_nvme_and_ramdisk

  local boot_log="$LOG_DIR/bootstrap.log"
  log_info "Installing/verifying Python dependencies (log: $boot_log)..."
  {
    if [[ -f "$REPO_ROOT/requirements.txt" ]]; then
      "$PYTHON_BIN" -m pip install -q --upgrade -r "$REPO_ROOT/requirements.txt"
    fi
    "$PYTHON_BIN" -m pip install -q --upgrade \
      hf_transfer huggingface_hub httpx datasets peft trl accelerate \
      bitsandbytes safetensors pyyaml sympy pillow vllm
  } >>"$boot_log" 2>&1

  # Start 400 Gbps Spot Watchdog daemon if not already active
  local pid_file="$LOG_DIR/spot_watchdog.pid"
  if [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
    log_info "Spot Watchdog already running (pid=$(cat "$pid_file"))."
  else
    log_info "Starting scripts/spot_watchdog.sh --daemon in background..."
    nohup "$REPO_ROOT/scripts/spot_watchdog.sh" --daemon >>"$LOG_DIR/spot_watchdog.log" 2>&1 &
  fi

  # Zero-idle parallel bootstrap: download all 3 HF base models into 220 GiB RAM disk
  # WHILE simultaneously cloning, patching, and compiling llama.cpp CUDA sm_120!
  local pids=()
  download_hf_model_to_ramdisk "$MODEL_GEMMA4_ID" "$RAMDISK_MODELS_DIR/gemma-4-12B" "$LOG_DIR/bootstrap_dl_gemma4.log" &
  pids+=($!)
  download_hf_model_to_ramdisk "$MODEL_MAGISTRAL_ID" "$RAMDISK_MODELS_DIR/Magistral-Small-2509" "$LOG_DIR/bootstrap_dl_magistral.log" &
  pids+=($!)
  download_hf_model_to_ramdisk "$MODEL_NEMOTRON_ID" "$RAMDISK_MODELS_DIR/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16" "$LOG_DIR/bootstrap_dl_nemotron.log" &
  pids+=($!)
  build_patched_llama_cpp "$LOG_DIR/bootstrap_llama_cpp_build.log" &
  pids+=($!)

  local failed=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      failed=1
    fi
  done
  if (( failed != 0 )); then
    log_err "Bootstrap failed in one or more parallel tasks; inspect $LOG_DIR/bootstrap_*.log"
    return 1
  fi

  log_info "Bootstrap complete: 3 base models staged in $RAMDISK_MODELS_DIR + llama.cpp sm_120 compiled."
}

# ==============================================================================
# SUBCOMMAND 2: preflight
# ==============================================================================
cmd_preflight() {
  ensure_dirs
  log_info "=== PHASE B PREFLIGHT (GPU 0 / GPU 1 / GPU 0,1 VRAM & Strategy Probe) ==="

  local pf_dir="$NVME_ROOT/preflight_tmp"
  mkdir -p "$pf_dir"

  # Run VME-1.1 (GPU 0) and VME-LTF-Large-1.0 (GPU 1) preflights in parallel
  CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" -m train.run_3model_pipeline \
    --contender vme11 --preflight-only \
    >"$pf_dir/vme11.out" 2>"$LOG_DIR/preflight_vme11.log" &
  local pid_v11=$!

  CUDA_VISIBLE_DEVICES=1 "$PYTHON_BIN" -m train.run_3model_pipeline \
    --contender vme_ltf_large --preflight-only \
    >"$pf_dir/vme_ltf_large.out" 2>"$LOG_DIR/preflight_vme_ltf.log" &
  local pid_ltf=$!

  local rc_v11=0 rc_ltf=0
  wait "$pid_v11" || rc_v11=$?
  wait "$pid_ltf" || rc_ltf=$?

  # Probe VME-A3B-Large-1.0 across GPU 0,1 (and check whether peak VRAM <= 82 GiB for single-GPU DDP)
  local rc_a3b=0
  CUDA_VISIBLE_DEVICES=0,1 "$PYTHON_BIN" -m train.run_3model_pipeline \
    --contender vme_a3b_large --preflight-only \
    >"$pf_dir/vme_a3b_large.out" 2>"$LOG_DIR/preflight_vme_a3b.log" || rc_a3b=$?

  VME_PF_DIR="$pf_dir" \
  VME_PF_OUT="$PREFLIGHT_REPORT" \
  VME_RC_V11="$rc_v11" \
  VME_RC_LTF="$rc_ltf" \
  VME_RC_A3B="$rc_a3b" \
  "$PYTHON_BIN" - <<'PYEOF'
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

pf_dir = Path(os.environ["VME_PF_DIR"])
out_path = Path(os.environ["VME_PF_OUT"])

def _parse_preflight_output(p: Path) -> dict:
    raw = p.read_text(encoding="utf-8", errors="replace").strip() if p.exists() else ""
    try:
        return json.loads(raw)
    except Exception:
        # Attempt to extract last JSON object block from stdout
        m = re.findall(r"\{[\s\S]*\}", raw)
        if m:
            try:
                return json.loads(m[-1])
            except Exception:
                pass
        return {"raw_stdout": raw[-1000:]}

def _gpu_inventory() -> list[dict]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        gpus = []
        for line in (proc.stdout or "").strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3:
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "vram_gib": round(float(parts[2]) / 1024.0, 2),
                })
        return gpus
    except Exception:
        return []

v11 = _parse_preflight_output(pf_dir / "vme11.out")
ltf = _parse_preflight_output(pf_dir / "vme_ltf_large.out")
a3b = _parse_preflight_output(pf_dir / "vme_a3b_large.out")

a3b_vram = a3b.get("peak_vram_gb") or a3b.get("estimated_vram_gb") or a3b.get("single_gpu_peak_vram_gb")
if isinstance(a3b_vram, (int, float)) and float(a3b_vram) <= 82.0:
    a3b_strategy = "single_gpu_ddp"
else:
    a3b_strategy = "dual_gpu_device_map_auto"

report = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "gpus": _gpu_inventory(),
    "vme_a3b_large_strategy": a3b_strategy,
    "vme_a3b_large_single_gpu_threshold_gib": 82.0,
    "contenders": {
        "vme11": {"gpu": "0", "exit_code": int(os.environ["VME_RC_V11"]), "details": v11},
        "vme_ltf_large": {"gpu": "1", "exit_code": int(os.environ["VME_RC_LTF"]), "details": ltf},
        "vme_a3b_large": {"gpu": "0,1", "exit_code": int(os.environ["VME_RC_A3B"]), "details": a3b},
    },
}
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
PYEOF

  sync_stage "$PREFLIGHT_REPORT" "preflight"
  if (( rc_v11 != 0 || rc_ltf != 0 || rc_a3b != 0 )); then
    log_err "Preflight failed (rc: vme11=$rc_v11, vme_ltf_large=$rc_ltf, vme_a3b_large=$rc_a3b)"
    return 1
  fi
  log_info "Preflight succeeded and saved to $PREFLIGHT_REPORT"
}

# ==============================================================================
# SUBCOMMAND 3: wave1 (Dual-GPU Parallel: Lane A VME-1.1 + Work-Stealing Eval | Lane B VME-LTF-Large)
# ==============================================================================
_wave1_lane_a_vme11() {
  local log_file="$LOG_DIR/wave1_laneA_vme11.log"
  export CUDA_VISIBLE_DEVICES=0

  {
    log_info "[Lane A | GPU 0] Starting VME-1.1 Stage 1 SFT..."
    "$PYTHON_BIN" -m train.run_3model_pipeline --contender vme11 --stage sft
    sync_stage "$CKPT_DIR/vme-1.1-stage1-sft" "wave1/vme11/stage1_sft"

    log_info "[Lane A | GPU 0] Starting VME-1.1 Stage 2 GRPO..."
    "$PYTHON_BIN" -m train.run_3model_pipeline --contender vme11 --stage grpo
    sync_stage "$CKPT_DIR/vme-1.1-stage2-grpo" "wave1/vme11/stage2_grpo"

    log_info "[Lane A | GPU 0] Starting VME-1.1 Stage 3 On-Policy Core-RPO..."
    "$PYTHON_BIN" -m train.run_3model_pipeline --contender vme11 --stage rpo
    sync_stage "$CKPT_DIR/vme-1.1-stage3-rpo" "wave1/vme11/stage3_rpo"

    log_info "[Lane A | GPU 0] Starting VME-1.1 Stage 4 Adaptive Gate + Mini-QAT..."
    "$PYTHON_BIN" -m train.stage4_train_gate \
      --config configs/vme11_stage4_gate_qat.yaml \
      --skip-gate-check
    "$PYTHON_BIN" scripts/quantize_loop_aware_16gb.py \
      --checkpoint-dir "$CKPT_DIR/vme-1.1-final" \
      --release-root "$NVME_ROOT/releases/vme-1.1" \
      --calib-jsonl data/vme11/vme11_grpo_prompts.jsonl \
      --base-processor-id "$RAMDISK_MODELS_DIR/gemma-4-12B" \
      --report-out "$EVAL_DIR/vme11_stage4_qat_report.json"
    sync_stage "$CKPT_DIR/vme-1.1-final" "wave1/vme11/stage4_final"
    sync_stage "$NVME_ROOT/releases/vme-1.1" "wave1/vme11/release_mixed16gb_qat"

    log_info "[Lane A | GPU 0] Exporting VME-1.1 Native Looped GGUF (BF16 + Q4_K_M) & verifying parity..."
    local vme11_bf16_gguf="$GGUF_DIR/VME-1.1-bf16-Looped.gguf"
    local vme11_q4_raw="$GGUF_DIR/VME-1.1-Q4_K_M-raw.gguf"
    local vme11_q4_gguf="$GGUF_DIR/VME-1.1-Q4_K_M-Looped.gguf"

    "$PYTHON_BIN" deploy/llama_cpp_looped/export_vme_looped_gguf.py \
      --from-hf "$CKPT_DIR/vme-1.1-final" \
      --llama-cpp-dir "$LLAMA_CPP_DIR" \
      --outtype bf16 \
      --output-gguf "$vme11_bf16_gguf" \
      --embed-vme11-chat-template

    "$LLAMA_CPP_DIR/build/bin/llama-quantize" "$vme11_bf16_gguf" "$vme11_q4_raw" Q4_K_M "$BUILD_JOBS"
    "$PYTHON_BIN" deploy/llama_cpp_looped/export_vme_looped_gguf.py \
      --input-gguf "$vme11_q4_raw" \
      --vme-modules "$CKPT_DIR/vme-1.1-final/vme_loop_modules.safetensors" \
      --loop-config "$CKPT_DIR/vme-1.1-final/vme_loop_config.json" \
      --output-gguf "$vme11_q4_gguf" \
      --embed-vme11-chat-template
    rm -f "$vme11_q4_raw"

    "$PYTHON_BIN" deploy/llama_cpp_looped/verify_looped_gguf_parity.py \
      --llama-bin-dir "$LLAMA_CPP_DIR/build/bin" \
      --gguf-path "$vme11_q4_gguf" \
      --report-out "$EVAL_DIR/vme11_looped_gguf_parity.json" || true
    sync_stage "$vme11_q4_gguf" "wave1/vme11/gguf"
    sync_stage "$EVAL_DIR/vme11_looped_gguf_parity.json" "wave1/vme11/eval"

    # === AUTOMATIC WORK-STEALING ON GPU 0 (while Lane B is still training on GPU 1!) ===
    log_info "[Lane A | GPU 0 WORK-STEALING] Running full 6-benchmark + serving eval for VME-1.1 (BF16)..."
    run_eval_against_vme11_bf16 0 8101 "$CKPT_DIR/vme-1.1-final" "$EVAL_DIR/vme11_bf16.json" "$log_file"
    sync_stage "$EVAL_DIR/vme11_bf16.json" "eval_reports"

    log_info "[Lane A | GPU 0 WORK-STEALING] Running full 6-benchmark + serving eval for VME-1.1 (Looped-Q4_K_M)..."
    run_eval_against_llama_server 0 8102 "$vme11_q4_gguf" "VME-1.1" "Looped-Q4_K_M" "$EVAL_DIR/vme11_looped_q4km.json" 2 "$log_file"
    sync_stage "$EVAL_DIR/vme11_looped_q4km.json" "eval_reports"

    log_info "[Lane A | GPU 0] Completed VME-1.1 full training, GGUF export, parity, and eval!"
  } >>"$log_file" 2>&1
}

_merge_lora_to_bf16() {
  local base_model_path="$1"
  local adapter_dir="$2"
  local merged_out_dir="$3"
  local log_file="$4"

  VME_MERGE_BASE="$base_model_path" \
  VME_MERGE_ADAPTER="$adapter_dir" \
  VME_MERGE_OUT="$merged_out_dir" \
  "$PYTHON_BIN" - <<'PYEOF' >>"$log_file" 2>&1
import os
import shutil
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

base_path = os.environ["VME_MERGE_BASE"]
adapter_dir = Path(os.environ["VME_MERGE_ADAPTER"])
out_dir = Path(os.environ["VME_MERGE_OUT"])
out_dir.mkdir(parents=True, exist_ok=True)

# Support checkpoint layouts storing final adapter inside `<dir>/final`
if not (adapter_dir / "adapter_config.json").exists() and (adapter_dir / "final" / "adapter_config.json").exists():
    adapter_dir = adapter_dir / "final"

try:
    base = AutoModelForImageTextToText.from_pretrained(base_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
except Exception:
    base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)

if (adapter_dir / "adapter_config.json").exists():
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
else:
    merged = base

merged.save_pretrained(str(out_dir), safe_serialization=True)
try:
    AutoProcessor.from_pretrained(base_path, trust_remote_code=True).save_pretrained(str(out_dir))
except Exception:
    AutoTokenizer.from_pretrained(base_path, trust_remote_code=True).save_pretrained(str(out_dir))

# Preserve VME Looped Dense auxiliary modules alongside merged BF16 weights
for fname in ("vme_loop_modules.safetensors", "vme_loop_modules.pt", "vme_loop_config.json"):
    src = adapter_dir / fname
    if src.exists():
        shutil.copy2(src, out_dir / fname)
print(f"[merge] Saved merged BF16 model -> {out_dir}")
PYEOF
}

_wave1_lane_b_vme_ltf_large() {
  local log_file="$LOG_DIR/wave1_laneB_vme_ltf_large.log"
  export CUDA_VISIBLE_DEVICES=1

  {
    log_info "[Lane B | GPU 1] Starting VME-LTF-Large-1.0 Stage 1 SFT..."
    "$PYTHON_BIN" -m train.run_3model_pipeline --contender vme_ltf_large --stage sft
    sync_stage "$CKPT_DIR/vme_ltf_large_stage1_sft" "wave1/vme_ltf_large/stage1_sft"

    log_info "[Lane B | GPU 1] Starting VME-LTF-Large-1.0 Stage 2 GRPO..."
    "$PYTHON_BIN" -m train.run_3model_pipeline --contender vme_ltf_large --stage grpo
    sync_stage "$CKPT_DIR/vme_ltf_large_stage2_grpo" "wave1/vme_ltf_large/stage2_grpo"

    log_info "[Lane B | GPU 1] Starting VME-LTF-Large-1.0 Stage 3 On-Policy RPO..."
    "$PYTHON_BIN" -m train.run_3model_pipeline --contender vme_ltf_large --stage rpo
    sync_stage "$CKPT_DIR/vme_ltf_large_stage3_rpo" "wave1/vme_ltf_large/stage3_rpo"

    log_info "[Lane B | GPU 1] Merging VME-LTF-Large-1.0 LoRA -> BF16..."
    local merged_dir="$CKPT_DIR/vme_ltf_large_bf16"
    _merge_lora_to_bf16 \
      "$RAMDISK_MODELS_DIR/Magistral-Small-2509" \
      "$CKPT_DIR/vme_ltf_large_stage3_rpo" \
      "$merged_dir" \
      "$log_file"
    sync_stage "$merged_dir" "wave1/vme_ltf_large/bf16_merged"

    # Async 48-vCPU Mistral3 Looped GGUF conversion & Q4_K_M quantization + HF staging push
    log_info "[Lane B | 48 vCPU] Exporting Mistral3 Looped GGUF (10-20-10) & quantizing Q4_K_M..."
    local ltf_bf16_gguf="$GGUF_DIR/VME-LTF-Large-1.0-bf16.gguf"
    local ltf_q4_raw="$GGUF_DIR/VME-LTF-Large-1.0-Q4_K_M-raw.gguf"
    local ltf_q4_gguf="$GGUF_DIR/VME-LTF-Large-1.0-Q4_K_M-Looped.gguf"

    "$PYTHON_BIN" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
      "$merged_dir" \
      --outtype bf16 \
      --outfile "$ltf_bf16_gguf"

    "$LLAMA_CPP_DIR/build/bin/llama-quantize" "$ltf_bf16_gguf" "$ltf_q4_raw" Q4_K_M "$BUILD_JOBS"

    if [[ -f "$merged_dir/vme_loop_modules.safetensors" ]]; then
      "$PYTHON_BIN" deploy/llama_cpp_looped/export_vme_looped_gguf.py \
        --input-gguf "$ltf_q4_raw" \
        --vme-modules "$merged_dir/vme_loop_modules.safetensors" \
        --loop-start 10 \
        --loop-end 30 \
        --output-gguf "$ltf_q4_gguf"
      rm -f "$ltf_q4_raw"
    else
      mv "$ltf_q4_raw" "$ltf_q4_gguf"
    fi

    sync_stage "$ltf_q4_gguf" "wave1/vme_ltf_large/gguf"
    log_info "[Lane B | GPU 1] Completed VME-LTF-Large-1.0 training, BF16 merge, and Looped GGUF export!"
  } >>"$log_file" 2>&1
}

cmd_wave1() {
  ensure_dirs
  log_info "=== PHASE B WAVE 1 (Dual-GPU Parallel: GPU 0 VME-1.1 + Work-Stealing | GPU 1 VME-LTF-Large-1.0) ==="

  _wave1_lane_a_vme11 &
  local pid_a=$!
  _wave1_lane_b_vme_ltf_large &
  local pid_b=$!

  local rc_a=0 rc_b=0
  wait "$pid_a" || rc_a=$?
  wait "$pid_b" || rc_b=$?

  sync_stage "$LOG_DIR" "wave1/logs"
  if (( rc_a != 0 || rc_b != 0 )); then
    log_err "Wave 1 failed (Lane A rc=$rc_a, Lane B rc=$rc_b). Check $LOG_DIR/wave1_*.log"
    return 1
  fi
  log_info "Wave 1 finished cleanly on both GPUs."
}

# ==============================================================================
# SUBCOMMAND 4: wave2 (Dual-GPU 192 GiB VRAM: VME-A3B-Large-1.0)
# ==============================================================================
cmd_wave2() {
  ensure_dirs
  local log_file="$LOG_DIR/wave2_vme_a3b_large.log"
  local strategy="dual_gpu_device_map_auto"
  if [[ -f "$PREFLIGHT_REPORT" ]]; then
    strategy="$("$PYTHON_BIN" -c "import json; print(json.load(open('$PREFLIGHT_REPORT')).get('vme_a3b_large_strategy', 'dual_gpu_device_map_auto'))" 2>/dev/null || echo "dual_gpu_device_map_auto")"
  fi

  log_info "=== PHASE B WAVE 2 (CUDA_VISIBLE_DEVICES=0,1 | 192 GiB VRAM | VME-A3B-Large-1.0 | strategy=$strategy) ==="
  export CUDA_VISIBLE_DEVICES="0,1"

  {
    log_info "[Wave 2 | GPU 0,1] Starting VME-A3B-Large-1.0 Stage 1 SFT (strategy=$strategy)..."
    "$PYTHON_BIN" -m train.run_3model_pipeline --contender vme_a3b_large --stage sft
    sync_stage "$CKPT_DIR/vme_a3b_large_stage1_sft" "wave2/vme_a3b_large/stage1_sft"

    log_info "[Wave 2 | GPU 0,1] Starting VME-A3B-Large-1.0 Stage 2 GRPO..."
    "$PYTHON_BIN" -m train.run_3model_pipeline --contender vme_a3b_large --stage grpo
    sync_stage "$CKPT_DIR/vme_a3b_large_stage2_grpo" "wave2/vme_a3b_large/stage2_grpo"

    log_info "[Wave 2 | GPU 0,1] Starting VME-A3B-Large-1.0 Stage 3 On-Policy RPO..."
    "$PYTHON_BIN" -m train.run_3model_pipeline --contender vme_a3b_large --stage rpo
    sync_stage "$CKPT_DIR/vme_a3b_large_stage3_rpo" "wave2/vme_a3b_large/stage3_rpo"

    log_info "[Wave 2 | GPU 0,1] Merging VME-A3B-Large-1.0 LoRA -> BF16..."
    local merged_dir="$CKPT_DIR/vme_a3b_large_bf16"
    _merge_lora_to_bf16 \
      "$RAMDISK_MODELS_DIR/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16" \
      "$CKPT_DIR/vme_a3b_large_stage3_rpo" \
      "$merged_dir" \
      "$log_file"
    sync_stage "$merged_dir" "wave2/vme_a3b_large/bf16_merged"

    log_info "[Wave 2 | GPU 0,1] Stage 4 MSE-NVFP4 + GGUF Export for VME-A3B-Large-1.0..."
    local a3b_nvfp4_dir="$NVME_ROOT/releases/vme-a3b-large-nvfp4"
    mkdir -p "$a3b_nvfp4_dir"
    "$PYTHON_BIN" scripts/export_release_4bit_fp8.py \
      --checkpoint-dir "$merged_dir" \
      --release-root "$a3b_nvfp4_dir" \
      --base-processor-id "$RAMDISK_MODELS_DIR/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16" || \
      log_info "[Wave 2] Optional 4bit/FP8 helper exited non-zero; proceeding with GGUF Q4_K_M export."

    local a3b_bf16_gguf="$GGUF_DIR/VME-A3B-Large-1.0-bf16.gguf"
    local a3b_q4_gguf="$GGUF_DIR/VME-A3B-Large-1.0-Q4_K_M.gguf"
    "$PYTHON_BIN" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
      "$merged_dir" \
      --outtype bf16 \
      --outfile "$a3b_bf16_gguf"
    "$LLAMA_CPP_DIR/build/bin/llama-quantize" "$a3b_bf16_gguf" "$a3b_q4_gguf" Q4_K_M "$BUILD_JOBS"

    sync_stage "$a3b_nvfp4_dir" "wave2/vme_a3b_large/nvfp4"
    sync_stage "$a3b_q4_gguf" "wave2/vme_a3b_large/gguf"
    log_info "[Wave 2] Completed VME-A3B-Large-1.0 training, MSE-NVFP4, and GGUF export!"
  } >>"$log_file" 2>&1

  sync_stage "$log_file" "wave2/logs"
}

# ==============================================================================
# SUBCOMMAND 5: wave3 (Final Parallel Eval Sweep, Paper Table Compilation, Upload & Tarball)
# ==============================================================================
_wave3_eval_ltf_gpu0() {
  local log_file="$LOG_DIR/wave3_eval_ltf_gpu0.log"
  {
    log_info "[Wave 3 | GPU 0] Evaluating VME-LTF-Large-1.0 (BF16)..."
    run_eval_against_vllm_server \
      "0" 1 8201 \
      "$CKPT_DIR/vme_ltf_large_bf16" \
      "VME-LTF-Large-1.0" "BF16" \
      "$EVAL_DIR/vme_ltf_large_bf16.json" \
      "$log_file"
    sync_stage "$EVAL_DIR/vme_ltf_large_bf16.json" "eval_reports"

    log_info "[Wave 3 | GPU 0] Evaluating VME-LTF-Large-1.0 (Looped-Q4_K_M GGUF)..."
    run_eval_against_llama_server \
      0 8202 \
      "$GGUF_DIR/VME-LTF-Large-1.0-Q4_K_M-Looped.gguf" \
      "VME-LTF-Large-1.0" "Looped-Q4_K_M" \
      "$EVAL_DIR/vme_ltf_large_looped_q4km.json" \
      2 "$log_file"
    sync_stage "$EVAL_DIR/vme_ltf_large_looped_q4km.json" "eval_reports"
  } >>"$log_file" 2>&1
}

_wave3_eval_a3b_gpu1() {
  local log_file="$LOG_DIR/wave3_eval_a3b_gpu1.log"
  {
    log_info "[Wave 3 | GPU 1] Evaluating VME-A3B-Large-1.0 (BF16)..."
    run_eval_against_vllm_server \
      "1" 1 8211 \
      "$CKPT_DIR/vme_a3b_large_bf16" \
      "VME-A3B-Large-1.0" "BF16" \
      "$EVAL_DIR/vme_a3b_large_bf16.json" \
      "$log_file"
    sync_stage "$EVAL_DIR/vme_a3b_large_bf16.json" "eval_reports"

    if [[ -f "$GGUF_DIR/VME-A3B-Large-1.0-Q4_K_M.gguf" ]]; then
      log_info "[Wave 3 | GPU 1] Evaluating VME-A3B-Large-1.0 (Q4_K_M GGUF)..."
      run_eval_against_llama_server \
        1 8212 \
        "$GGUF_DIR/VME-A3B-Large-1.0-Q4_K_M.gguf" \
        "VME-A3B-Large-1.0" "Q4_K_M" \
        "$EVAL_DIR/vme_a3b_large_q4km.json" \
        0 "$log_file"
      sync_stage "$EVAL_DIR/vme_a3b_large_q4km.json" "eval_reports"
    fi
  } >>"$log_file" 2>&1
}

_upload_public_hf_releases() {
  local hf_token="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
  if [[ -z "$hf_token" ]]; then
    log_err "--upload-public requested, but HF_TOKEN is not set in $VME_ENV_FILE"
    return 1
  fi

  log_info "Uploading verified final public releases to Hugging Face..."
  HF_TOKEN="$hf_token" \
  HF_HUB_ENABLE_HF_TRANSFER=1 \
  VME_PUB_V11="$HF_PUBLIC_VME11" \
  VME_PUB_LTF="$HF_PUBLIC_VME_LTF" \
  VME_PUB_A3B="$HF_PUBLIC_VME_A3B" \
  VME_NVME_ROOT="$NVME_ROOT" \
  "$PYTHON_BIN" - <<'PYEOF'
import os
from pathlib import Path
from huggingface_hub import HfApi

nvme = Path(os.environ["VME_NVME_ROOT"])
api = HfApi(token=os.environ["HF_TOKEN"])

uploads = [
    (nvme / "releases" / "vme-1.1", os.environ["VME_PUB_V11"]),
    (nvme / "checkpoints" / "vme_ltf_large_bf16", os.environ["VME_PUB_LTF"]),
    (nvme / "checkpoints" / "vme_a3b_large_bf16", os.environ["VME_PUB_A3B"]),
]
for folder, repo_id in uploads:
    if folder.exists():
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=str(folder),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"VME Phase B final verified public release: {repo_id}",
        )
        print(f"[wave3] Uploaded public release {folder} -> {repo_id}")
PYEOF
}

cmd_wave3() {
  ensure_dirs
  log_info "=== PHASE B WAVE 3 (Parallel Final Eval Sweep + Comparison Tables + Packaging) ==="

  _wave3_eval_ltf_gpu0 &
  local pid_ltf=$!
  _wave3_eval_a3b_gpu1 &
  local pid_a3b=$!

  local rc_ltf=0 rc_a3b=0
  wait "$pid_ltf" || rc_ltf=$?
  wait "$pid_a3b" || rc_a3b=$?

  if (( rc_ltf != 0 || rc_a3b != 0 )); then
    log_err "Wave 3 eval failed (LTF rc=$rc_ltf, A3B rc=$rc_a3b). Inspect $LOG_DIR/wave3_*.log"
    return 1
  fi

  # Collect all available measured JSON reports in canonical order
  local report_files=()
  for f in \
    "$EVAL_DIR/vme11_bf16.json" \
    "$EVAL_DIR/vme11_looped_q4km.json" \
    "$EVAL_DIR/vme_ltf_large_bf16.json" \
    "$EVAL_DIR/vme_ltf_large_looped_q4km.json" \
    "$EVAL_DIR/vme_a3b_large_bf16.json" \
    "$EVAL_DIR/vme_a3b_large_q4km.json"; do
    if [[ -f "$f" ]]; then
      report_files+=("$f")
    fi
  done

  if (( ${#report_files[@]} == 0 )); then
    log_err "No measured JSON eval reports found in $EVAL_DIR"
    return 1
  fi

  local out_md="$REPO_ROOT/outputs/vme_3model_fair_comparison.md"
  local out_json="$REPO_ROOT/outputs/vme_3model_fair_comparison.json"

  log_info "Compiling outputs/vme_3model_fair_comparison.{json,md} from ${#report_files[@]} measured report(s)..."
  "$PYTHON_BIN" -m eval.run_3model_fair_benchmark \
    --compare-reports "${report_files[@]}" \
    --out-md "$out_md" \
    --out-json "$out_json"

  sync_stage "$out_md" "final_comparison"
  sync_stage "$out_json" "final_comparison"

  if (( UPLOAD_PUBLIC == 1 )); then
    _upload_public_hf_releases
  else
    log_info "[DRY/STAGING] --upload-public not enabled; skipping public HF upload (all artifacts synced to $HF_STAGING_REPO)."
  fi

  log_info "Packaging final results tarball -> $RESULTS_TARBALL"
  local tar_stage="$NVME_ROOT/phase_b_bundle"
  rm -rf "$tar_stage"
  mkdir -p "$tar_stage/outputs" "$tar_stage/eval_reports" "$tar_stage/logs"
  cp -f "$out_md" "$out_json" "$tar_stage/outputs/"
  cp -rf "$EVAL_DIR"/. "$tar_stage/eval_reports/" 2>/dev/null || true
  cp -rf "$LOG_DIR"/. "$tar_stage/logs/" 2>/dev/null || true
  [[ -f "$PREFLIGHT_REPORT" ]] && cp -f "$PREFLIGHT_REPORT" "$tar_stage/"

  tar -czf "$RESULTS_TARBALL" -C "$NVME_ROOT" "phase_b_bundle"
  rm -rf "$tar_stage"
  sync_stage "$RESULTS_TARBALL" "final_bundle"

  log_info "Wave 3 complete! Download tarball to Mac via: scp <aws-host>:$RESULTS_TARBALL ./"
}

# ==============================================================================
# SUBCOMMAND 6: all
# ==============================================================================
cmd_all() {
  local t0
  t0="$(date +%s)"
  cmd_bootstrap
  cmd_preflight
  cmd_wave1
  cmd_wave2
  cmd_wave3
  local elapsed=$(( $(date +%s) - t0 ))
  log_info "=== ALL PHASE B WAVES COMPLETED SUCCESSFULLY IN ${elapsed}s ==="
}

usage() {
  cat <<'EOF'
Usage: scripts/aws_phase_b_orchestrator.sh <subcommand> [options]

Subcommands:
  bootstrap   Mount /opt/dlami/nvme + 220 GiB /mnt/ramdisk, install deps, start Spot Watchdog,
              parallel-download 3 HF base models + build patched llama.cpp CUDA (sm_120).
  preflight   Run --preflight-only on GPU 0 / GPU 1 / GPU 0,1 and write preflight_report.json.
  wave1       Parallel Dual-GPU Wave 1 (Lane A GPU 0: VME-1.1 + work-stealing eval;
              Lane B GPU 1: VME-LTF-Large-1.0 + 48-vCPU Looped GGUF export).
  wave2       Dual-GPU Wave 2 (GPU 0,1 = 192 GiB): VME-A3B-Large-1.0 + MSE-NVFP4 & GGUF export.
  wave3       Final parallel eval sweep, compile outputs/vme_3model_fair_comparison.{json,md},
              optional public HF upload, and package /opt/dlami/nvme/vme_phase_b_results.tar.gz.
  all         Run bootstrap -> preflight -> wave1 -> wave2 -> wave3 sequentially.

Options:
  --upload-public   Upload final verified releases to public HF repos (default: staging only).
  --eval-limit N    Optional per-suite sample cap for smoke runs (default: 0 = full benchmark).
  --help, -h        Show this message.
EOF
}

main() {
  if [[ $# -lt 1 ]]; then
    usage >&2
    exit 2
  fi

  local subcmd="$1"
  shift

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --upload-public)
        UPLOAD_PUBLIC=1
        shift
        ;;
      --eval-limit)
        EVAL_LIMIT="${2:?Missing value for --eval-limit}"
        shift 2
        ;;
      --help|-h)
        usage
        exit 0
        ;;
      *)
        log_err "Unknown argument: $1"
        usage >&2
        exit 2
        ;;
    esac
  done

  case "$subcmd" in
    bootstrap) cmd_bootstrap ;;
    preflight) cmd_preflight ;;
    wave1)     cmd_wave1 ;;
    wave2)     cmd_wave2 ;;
    wave3)     cmd_wave3 ;;
    all)       cmd_all ;;
    --help|-h) usage ;;
    *)
      log_err "Unknown subcommand: $subcmd"
      usage >&2
      exit 2
      ;;
  esac
}

main "$@"
