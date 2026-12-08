#!/usr/bin/env bash
# ==============================================================================
# VME Phase B — 400 Gbps AWS EC2 Spot Watchdog & HF Private Staging Sync
# ==============================================================================
# Polls AWS IMDSv2 spot/instance-action every 5 seconds.
# On 2-minute Spot interruption notice:
#   1. Logs exact UTC timestamp + IMDS interruption JSON payload.
#   2. Sends SIGUSR1 to active training processes to flush in-flight checkpoints.
#   3. Immediately pushes all latest checkpoints & logs in /opt/dlami/nvme/checkpoints/
#      to private Hugging Face staging repo (vantbhp/vme-phase-b-staging) over 400 Gbps.
#
# Usage:
#   scripts/spot_watchdog.sh --daemon
#   scripts/spot_watchdog.sh --sync-now <local_path> <remote_subdir> [--emergency]
#   source scripts/spot_watchdog.sh && vme_hf_sync_now <local_path> <remote_subdir>
# ==============================================================================

set -euo pipefail

VME_ENV_FILE="${VME_ENV_FILE:-$HOME/.vme_env}"
if [[ -f "$VME_ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  set -a
  source "$VME_ENV_FILE"
  set +a
fi

VME_NVME_ROOT="${VME_NVME_ROOT:-/opt/dlami/nvme}"
VME_CKPT_DIR="${VME_CKPT_DIR:-$VME_NVME_ROOT/checkpoints}"
VME_LOG_DIR="${VME_LOG_DIR:-$VME_NVME_ROOT/logs}"
VME_HF_STAGING_REPO="${VME_HF_STAGING_REPO:-vantbhp/vme-phase-b-staging}"
POLL_INTERVAL_SEC="${POLL_INTERVAL_SEC:-5}"
SPOT_WATCHDOG_LOG="${SPOT_WATCHDOG_LOG:-$VME_LOG_DIR/spot_watchdog.log}"
SPOT_WATCHDOG_PID_FILE="${SPOT_WATCHDOG_PID_FILE:-$VME_LOG_DIR/spot_watchdog.pid}"
IMDS_BASE_URL="${IMDS_BASE_URL:-http://169.254.169.254}"

_vme_resolve_python() {
  if [[ -n "${VME_PYTHON:-}" ]] && command -v "$VME_PYTHON" >/dev/null 2>&1; then
    printf '%s\n' "$VME_PYTHON"
    return 0
  fi
  local script_dir repo_root
  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  repo_root="$(cd "$script_dir/.." && pwd)"
  if [[ -x "$repo_root/.venv/bin/python" ]]; then
    printf '%s\n' "$repo_root/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  else
    command -v python
  fi
}

_vme_log() {
  local level="$1"
  shift
  local ts
  ts="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  local msg="[$ts] [spot_watchdog] [$level] $*"
  if [[ -d "$(dirname "$SPOT_WATCHDOG_LOG")" ]]; then
    printf '%s\n' "$msg" | tee -a "$SPOT_WATCHDOG_LOG" >&2
  else
    printf '%s\n' "$msg" >&2
  fi
}

vme_hf_sync_now() {
  local local_path="${1:?Usage: vme_hf_sync_now <local_path> <remote_subdir> [--emergency]}"
  local remote_subdir="${2:?Usage: vme_hf_sync_now <local_path> <remote_subdir> [--emergency]}"
  local mode="${3:-standard}"

  if [[ ! -e "$local_path" ]]; then
    _vme_log "WARN" "Sync skipped: local path does not exist: $local_path"
    return 0
  fi

  local hf_token="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
  if [[ -z "$hf_token" ]]; then
    _vme_log "WARN" "HF_TOKEN not set (check $VME_ENV_FILE); skipping staging sync for $local_path -> $VME_HF_STAGING_REPO/$remote_subdir"
    return 0
  fi

  local py_bin
  py_bin="$(_vme_resolve_python)"

  _vme_log "INFO" "Syncing $local_path -> hf://$VME_HF_STAGING_REPO/$remote_subdir (mode=$mode)"
  HF_TOKEN="$hf_token" \
  HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}" \
  VME_SYNC_LOCAL="$local_path" \
  VME_SYNC_SUBDIR="$remote_subdir" \
  VME_SYNC_REPO="$VME_HF_STAGING_REPO" \
  VME_SYNC_MODE="$mode" \
  "$py_bin" - <<'PYEOF'
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

local_path = Path(os.environ["VME_SYNC_LOCAL"]).resolve()
remote_subdir = os.environ["VME_SYNC_SUBDIR"].strip("/")
repo_id = os.environ["VME_SYNC_REPO"]
mode = os.environ.get("VME_SYNC_MODE", "standard")
token = os.environ["HF_TOKEN"]

api = HfApi(token=token)
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

t0 = time.perf_counter()
if local_path.is_file():
    path_in_repo = f"{remote_subdir}/{local_path.name}" if remote_subdir else local_path.name
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"VME Phase B sync ({mode}): {path_in_repo}",
    )
    print(f"[spot_watchdog] Uploaded file {local_path.name} -> {repo_id}/{path_in_repo} in {time.perf_counter() - t0:.2f}s")
else:
    # Always prioritize lightweight & critical artifacts (adapters, loop modules, metadata, logs);
    # in emergency Spot 2-min window exclude huge optimizer/scheduler/RNG state blobs so weights finish fast.
    ignore_patterns = [
        "*.tmp",
        "__pycache__/**",
        "**/__pycache__/**",
        "*.pyc",
    ]
    allow_patterns = None
    if mode == "--emergency" or mode == "emergency":
        allow_patterns = [
            "**/vme_loop_modules.*",
            "vme_loop_modules.*",
            "**/vme_loop_config.json",
            "vme_loop_config.json",
            "**/adapter_*",
            "adapter_*",
            "**/*.json",
            "*.json",
            "**/*.log",
            "*.log",
            "**/*.md",
            "*.md",
            "**/*.safetensors",
            "*.safetensors",
            "**/*.gguf",
            "*.gguf",
        ]
        ignore_patterns.extend([
            "**/optimizer.pt",
            "**/scheduler.pt",
            "**/rng_state*.pth",
            "**/scaler.pt",
            "**/global_step*/zero_pp_rank_*_optim_states.pt",
        ])

    api.upload_folder(
        folder_path=str(local_path),
        path_in_repo=remote_subdir,
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        commit_message=f"VME Phase B sync ({mode}): {remote_subdir}",
    )
    print(f"[spot_watchdog] Uploaded folder {local_path} -> {repo_id}/{remote_subdir} in {time.perf_counter() - t0:.2f}s")
PYEOF
}

_fetch_imdsv2_token() {
  curl -fsS --connect-timeout 2 --max-time 3 \
    -X PUT "${IMDS_BASE_URL}/latest/api/token" \
    -H "X-aws-ec2-metadata-token-ttl-seconds: 21600" 2>/dev/null || true
}

_handle_spot_interruption() {
  local action_payload="$1"
  local ts_slug
  ts_slug="$(date -u +"%Y%m%dT%H%M%SZ")"

  _vme_log "ALERT" "AWS SPOT 2-MINUTE INTERRUPTION NOTICE DETECTED! Payload: $action_payload"

  # Signal active VME training workers with SIGUSR1 so they can flush current step checkpoints
  _vme_log "ALERT" "Sending SIGUSR1 to active training processes..."
  pkill -USR1 -f "train\.(run_3model_pipeline|stage1_sft_colab_g4|stage2_dpo_socratic|stage3_rft_grpo|stage4_train_gate)" 2>/dev/null || true
  sleep 5

  # Immediately upload latest checkpoints and logs over 400 Gbps to HF private staging repo
  if [[ -d "$VME_CKPT_DIR" ]]; then
    _vme_log "ALERT" "Starting emergency 400 Gbps checkpoint sync from $VME_CKPT_DIR -> $VME_HF_STAGING_REPO/emergency_spot_${ts_slug}/checkpoints"
    vme_hf_sync_now "$VME_CKPT_DIR" "emergency_spot_${ts_slug}/checkpoints" "--emergency" || \
      _vme_log "ERROR" "Emergency checkpoint sync returned non-zero status"
  else
    _vme_log "WARN" "Checkpoint directory $VME_CKPT_DIR not found during emergency flush."
  fi

  if [[ -d "$VME_NVME_ROOT/eval_reports" ]]; then
    vme_hf_sync_now "$VME_NVME_ROOT/eval_reports" "emergency_spot_${ts_slug}/eval_reports" "--emergency" || true
  fi

  if [[ -d "$VME_LOG_DIR" ]]; then
    vme_hf_sync_now "$VME_LOG_DIR" "emergency_spot_${ts_slug}/logs" "--emergency" || true
  fi

  _vme_log "ALERT" "Emergency Spot interruption sync finished at $(date -u +"%Y-%m-%dT%H:%M:%SZ")."
}

run_daemon() {
  mkdir -p "$VME_LOG_DIR"
  echo "$$" > "$SPOT_WATCHDOG_PID_FILE"
  trap 'rm -f "$SPOT_WATCHDOG_PID_FILE"; _vme_log "INFO" "Spot watchdog stopped cleanly."; exit 0' SIGTERM SIGINT

  _vme_log "INFO" "Started AWS IMDSv2 Spot Watchdog (pid=$$, interval=${POLL_INTERVAL_SEC}s, ckpt_dir=$VME_CKPT_DIR, staging=$VME_HF_STAGING_REPO)"

  local token=""
  local token_refreshed_at=0
  local now body_and_code http_code body

  while true; do
    now="$(date +%s)"
    if [[ -z "$token" ]] || (( now - token_refreshed_at >= 18000 )); then
      token="$(_fetch_imdsv2_token)"
      if [[ -n "$token" ]]; then
        token_refreshed_at="$now"
      fi
    fi

    if [[ -n "$token" ]]; then
      body_and_code="$(
        curl -sS --connect-timeout 2 --max-time 3 \
          -H "X-aws-ec2-metadata-token: $token" \
          -w "\n%{http_code}" \
          "${IMDS_BASE_URL}/latest/meta-data/spot/instance-action" 2>/dev/null || printf '\n000'
      )"
      http_code="${body_and_code##*$'\n'}"
      body="${body_and_code%$'\n'*}"

      if [[ "$http_code" == "200" ]]; then
        _handle_spot_interruption "$body"
        rm -f "$SPOT_WATCHDOG_PID_FILE"
        exit 0
      elif [[ "$http_code" == "401" ]]; then
        # Force IMDSv2 token refresh on next tick
        token=""
      fi
    fi

    sleep "$POLL_INTERVAL_SEC"
  done
}

usage() {
  cat <<'EOF'
Usage:
  scripts/spot_watchdog.sh --daemon
  scripts/spot_watchdog.sh --sync-now <local_path> <remote_subdir> [--emergency]
  scripts/spot_watchdog.sh --help
EOF
}

main() {
  local cmd="${1:---daemon}"
  case "$cmd" in
    --daemon)
      run_daemon
      ;;
    --sync-now)
      shift
      if [[ $# -lt 2 ]]; then
        usage >&2
        exit 2
      fi
      vme_hf_sync_now "$1" "$2" "${3:-standard}"
      ;;
    --help|-h)
      usage
      ;;
    *)
      echo "Unknown option: $cmd" >&2
      usage >&2
      exit 2
      ;;
  esac
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  main "$@"
fi
