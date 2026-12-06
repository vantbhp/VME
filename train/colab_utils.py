"""Colab G4 (NVIDIA RTX PRO 6000 Blackwell 96GB) Runtime, Persistence & Tunnel Utilities.

Handles:
  - YAML config loading & Stage-Gate enforcement across sequential stages.
  - Ephemeral `/content` disk guard (`save_total_limit=1` checkpoint pruning).
  - Automatic checkpoint backup/restore to Google Drive and Hugging Face private repo.
  - Optional keep-alive thread & `colab-minitron-foundry` (`minitron.aisolofounder.dev`)
    Cloudflare tunnel management reading `CLOUDFLARE_TUNNEL_TOKEN` from `.env`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from dotenv import load_dotenv

logger = logging.getLogger("vme.colab_utils")


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"YAML config must be a mapping: {path}")
    return data


def enforce_previous_stage_gate(
    gate_report_path: str | Path | None,
    expected_previous_stage: int,
    *,
    allow_skip: bool = False,
) -> dict[str, Any]:
    """Verify the previous Stage-Gate Eval report passed before starting the next stage."""
    if allow_skip:
        logger.warning("Stage-Gate %d check explicitly skipped via CLI flag.", expected_previous_stage)
        return {"skipped": True, "stage": expected_previous_stage, "passed": True}

    if not gate_report_path:
        raise ValueError(
            f"Stage-Gate {expected_previous_stage} report path is required before launching Stage "
            f"{expected_previous_stage + 1}. Run `python -m eval.run_stage_gate --stage {expected_previous_stage}` first."
        )

    path = Path(gate_report_path)
    if not path.exists():
        raise FileNotFoundError(f"Stage-Gate report not found: {path}")

    report = json.loads(path.read_text(encoding="utf-8"))
    if int(report.get("stage", -1)) != expected_previous_stage:
        raise ValueError(
            f"Gate report stage mismatch: expected stage {expected_previous_stage}, got {report.get('stage')}."
        )
    if not bool(report.get("passed", False)):
        raise RuntimeError(
            f"BLOCKED: Stage-Gate {expected_previous_stage} did NOT pass "
            f"(failures={report.get('failures', [])}). Fix issues before advancing."
        )
    return report


def configure_blackwell_runtime() -> dict[str, Any]:
    """Configure PyTorch BF16/TF32 settings optimal for NVIDIA RTX PRO 6000 Blackwell 96GB."""
    load_dotenv()
    info: dict[str, Any] = {
        "cuda_available": torch.cuda.is_available(),
        "device_name": "cpu",
        "vram_gb": 0.0,
        "bf16_supported": False,
    }
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        props = torch.cuda.get_device_properties(0)
        info["device_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    return info


def get_free_disk_gb(path: str | Path = ".") -> float:
    target = Path(path)
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(str(target))
    return round(usage.free / (1024**3), 2)


def _resolve_hf_cache_dir(hf_cache_dir: str | Path | None = None) -> Path:
    if hf_cache_dir is not None:
        return Path(hf_cache_dir)
    hub_env = os.getenv("HF_HUB_CACHE", "").strip()
    if hub_env:
        return Path(hub_env)
    hf_home = os.getenv("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def cleanup_hf_cache_if_low_disk(
    min_free_disk_gb: float = 25.0,
    *,
    disk_path: str | Path | None = None,
    hf_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Prune Hugging Face cache entries oldest-first if free disk drops below `min_free_disk_gb`."""
    target_disk = Path(disk_path) if disk_path is not None else (
        Path("/content") if Path("/content").exists() else Path(".")
    )
    free_before = get_free_disk_gb(target_disk)
    cache_dir = _resolve_hf_cache_dir(hf_cache_dir)
    if free_before >= min_free_disk_gb:
        return {
            "triggered": False,
            "cache_dir": str(cache_dir),
            "free_before_gb": free_before,
            "free_after_gb": free_before,
            "freed_gb": 0.0,
            "removed_paths": [],
        }

    removed_paths: list[str] = []
    bytes_reclaimed = 0
    if cache_dir.exists():
        # 1. Remove stale lock/incomplete files first
        for pattern in ("*.incomplete", "*.lock"):
            for stale_file in cache_dir.rglob(pattern):
                if stale_file.is_file():
                    try:
                        sz = stale_file.stat().st_size
                        stale_file.unlink()
                        bytes_reclaimed += sz
                        removed_paths.append(str(stale_file))
                    except OSError:
                        pass

        # 2. Prune cached model/dataset directories oldest-first until threshold is met
        if get_free_disk_gb(target_disk) < min_free_disk_gb:
            candidates = [
                p for p in cache_dir.iterdir()
                if p.is_dir() and (p.name.startswith("models--") or p.name.startswith("datasets--") or p.name == ".locks")
            ]
            candidates.sort(key=lambda p: p.stat().st_mtime)
            for cand in candidates:
                if get_free_disk_gb(target_disk) >= min_free_disk_gb:
                    break
                sz = _dir_size_bytes(cand)
                shutil.rmtree(cand, ignore_errors=True)
                if not cand.exists():
                    bytes_reclaimed += sz
                    removed_paths.append(str(cand))

    free_after = get_free_disk_gb(target_disk)
    logger.warning(
        "[VME Disk Guard] Low disk (%.2f GB < %.2f GB): cleaned %d HF cache items, freed %.3f GB (now %.2f GB free).",
        free_before,
        min_free_disk_gb,
        len(removed_paths),
        bytes_reclaimed / (1024**3),
        free_after,
    )
    return {
        "triggered": True,
        "cache_dir": str(cache_dir),
        "free_before_gb": free_before,
        "free_after_gb": free_after,
        "freed_gb": round(bytes_reclaimed / (1024**3), 3),
        "removed_paths": removed_paths,
    }


_CKPT_STEP_RE = re.compile(r"checkpoint-(\d+)$")


def _checkpoint_step(path: Path) -> int:
    m = _CKPT_STEP_RE.search(path.name)
    return int(m.group(1)) if m else -1


def prune_local_checkpoints(output_dir: str | Path, save_total_limit: int = 1) -> list[Path]:
    """Keep only the newest `save_total_limit` checkpoint-* directories on ephemeral Colab disk."""
    root = Path(output_dir)
    if not root.exists() or save_total_limit < 1:
        return []
    ckpts = [p for p in root.iterdir() if p.is_dir() and _CKPT_STEP_RE.search(p.name)]
    ckpts.sort(key=_checkpoint_step)
    removed: list[Path] = []
    while len(ckpts) > save_total_limit:
        oldest = ckpts.pop(0)
        shutil.rmtree(oldest, ignore_errors=True)
        removed.append(oldest)
    return removed


def find_latest_checkpoint(
    local_output_dir: str | Path,
    drive_backup_dir: str | Path | None = None,
) -> Path | None:
    """Locate the highest-step checkpoint locally first, falling back to Google Drive mirror."""
    candidates: list[Path] = []
    for base in (local_output_dir, drive_backup_dir):
        if not base:
            continue
        p = Path(base)
        if not p.exists():
            continue
        for child in p.iterdir():
            if child.is_dir() and _CKPT_STEP_RE.search(child.name):
                candidates.append(child)
    if not candidates:
        return None
    candidates.sort(key=_checkpoint_step)
    return candidates[-1]


@dataclass
class ColabPersistenceConfig:
    sync_to_drive: bool = True
    drive_backup_dir: str = ""
    sync_to_hf_private: bool = False
    hf_private_repo: str = ""
    hf_subfolder: str = ""
    save_total_limit: int = 1
    min_free_disk_gb: float = 25.0

    @classmethod
    def from_yaml_section(cls, section: dict[str, Any] | None) -> "ColabPersistenceConfig":
        load_dotenv()
        sec = section or {}
        drive_env = str(sec.get("drive_backup_dir_env", "COLAB_DRIVE_BACKUP_DIR"))
        hf_env = str(sec.get("hf_private_repo_env", "HF_PRIVATE_REPO"))
        return cls(
            sync_to_drive=bool(sec.get("sync_to_drive", True)),
            drive_backup_dir=os.getenv(drive_env, "").strip(),
            sync_to_hf_private=bool(sec.get("sync_to_hf_private", False)),
            hf_private_repo=os.getenv(hf_env, "").strip(),
            hf_subfolder=str(sec.get("hf_subfolder", "")),
            save_total_limit=int(sec.get("save_total_limit", 1)),
            min_free_disk_gb=float(sec.get("min_free_disk_gb", 25.0)),
        )


class ColabCheckpointSyncManager:
    """Prunes `/content` to `save_total_limit=1` and syncs checkpoints to Drive / HF private repo."""

    def __init__(self, cfg: ColabPersistenceConfig) -> None:
        self.cfg = cfg

    def sync_checkpoint(self, local_ckpt_dir: str | Path, *, parent_output_dir: str | Path | None = None) -> dict[str, Any]:
        src = Path(local_ckpt_dir)
        result: dict[str, Any] = {
            "source": str(src),
            "drive_synced": False,
            "hf_synced": False,
            "pruned_local": [],
            "free_disk_gb": get_free_disk_gb(src.parent),
        }

        if self.cfg.sync_to_drive and self.cfg.drive_backup_dir:
            drive_root = Path(self.cfg.drive_backup_dir)
            if self.cfg.hf_subfolder:
                drive_root = drive_root / self.cfg.hf_subfolder
            drive_root.mkdir(parents=True, exist_ok=True)
            dst = drive_root / src.name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            prune_local_checkpoints(drive_root, save_total_limit=max(2, self.cfg.save_total_limit))
            result["drive_synced"] = True
            result["drive_dest"] = str(dst)

        if self.cfg.sync_to_hf_private and self.cfg.hf_private_repo:
            hf_token = os.getenv("HF_TOKEN", "").strip()
            if hf_token and hf_token != "hf_REPLACE_ME":
                from huggingface_hub import HfApi

                api = HfApi(token=hf_token)
                api.create_repo(
                    repo_id=self.cfg.hf_private_repo,
                    repo_type="model",
                    private=True,
                    exist_ok=True,
                )
                path_in_repo = (
                    f"{self.cfg.hf_subfolder}/{src.name}" if self.cfg.hf_subfolder else src.name
                )
                api.upload_folder(
                    folder_path=str(src),
                    repo_id=self.cfg.hf_private_repo,
                    path_in_repo=path_in_repo,
                    repo_type="model",
                )
                result["hf_synced"] = True
                result["hf_dest"] = f"{self.cfg.hf_private_repo}/{path_in_repo}"

        if parent_output_dir is not None:
            pruned = prune_local_checkpoints(parent_output_dir, save_total_limit=self.cfg.save_total_limit)
            result["pruned_local"] = [str(p) for p in pruned]
            result["free_disk_gb"] = get_free_disk_gb(parent_output_dir)

        return result


class ColabKeepAliveAndTunnel:
    """Maintains session heartbeat, HF cache disk guard, and `colab-minitron-foundry` Cloudflare tunnel."""

    def __init__(
        self,
        *,
        heartbeat_interval_sec: int = 300,
        tunnel_name: str = "colab-minitron-foundry",
        tunnel_hostname: str = "minitron.aisolofounder.dev",
        min_free_disk_gb: float = 25.0,
        tunnel_probe_timeout_sec: float = 5.0,
        auto_restart_tunnel: bool = True,
    ) -> None:
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self.tunnel_name = tunnel_name
        self.tunnel_hostname = tunnel_hostname
        self.min_free_disk_gb = min_free_disk_gb
        self.tunnel_probe_timeout_sec = tunnel_probe_timeout_sec
        self.auto_restart_tunnel = auto_restart_tunnel
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._tunnel_proc: subprocess.Popen[str] | None = None
        self._last_tunnel_health: dict[str, Any] | None = None

    def probe_tunnel_health(self, *, timeout_sec: float | None = None) -> dict[str, Any]:
        """Probe local `cloudflared` process and remote tunnel hostname reachability (zero secrets logged)."""
        timeout = float(timeout_sec if timeout_sec is not None else self.tunnel_probe_timeout_sec)
        proc_alive = self._tunnel_proc is not None and self._tunnel_proc.poll() is None
        http_status: int | None = None
        edge_reachable = False
        error: str | None = None

        if self.tunnel_hostname:
            url = f"https://{self.tunnel_hostname}"
            try:
                import httpx

                with httpx.Client(timeout=timeout, follow_redirects=False) as client:
                    resp = client.get(url)
                    http_status = int(resp.status_code)
                    edge_reachable = http_status < 500 or http_status in (502, 530)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

        health = {
            "tunnel_name": self.tunnel_name,
            "hostname": self.tunnel_hostname,
            "process_alive": proc_alive,
            "http_status": http_status,
            "edge_reachable": edge_reachable,
            "checked_at": time.time(),
            "error": error,
        }
        self._last_tunnel_health = health
        return health

    def start_heartbeat(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        def _beat() -> None:
            disk_root = "/content" if Path("/content").exists() else "."
            while not self._stop_event.wait(self.heartbeat_interval_sec):
                free_gb = get_free_disk_gb(disk_root)
                if free_gb < self.min_free_disk_gb:
                    cleanup_res = cleanup_hf_cache_if_low_disk(
                        self.min_free_disk_gb, disk_path=disk_root
                    )
                    free_gb = cleanup_res["free_after_gb"]
                health = self.probe_tunnel_health()
                if (
                    self.auto_restart_tunnel
                    and not health["process_alive"]
                    and os.getenv("CLOUDFLARE_TUNNEL_TOKEN", "").strip() not in ("", "REPLACE_ME")
                ):
                    self.ensure_cloudflare_tunnel()
                logger.info(
                    "[VME Keep-Alive] tunnel=%s host=%s proc_alive=%s http_status=%s free_disk_gb=%.2f",
                    self.tunnel_name,
                    self.tunnel_hostname,
                    health["process_alive"],
                    health["http_status"],
                    free_gb,
                )

        self._thread = threading.Thread(target=_beat, daemon=True, name="vme-colab-keepalive")
        self._thread.start()

    def ensure_cloudflare_tunnel(self) -> bool:
        """Start `cloudflared` tunnel using `CLOUDFLARE_TUNNEL_TOKEN` from environment if installed."""
        load_dotenv()
        token = os.getenv("CLOUDFLARE_TUNNEL_TOKEN", "").strip()
        if not token or token == "REPLACE_ME":
            logger.info("CLOUDFLARE_TUNNEL_TOKEN not set; skipping tunnel startup.")
            return False
        cloudflared = shutil.which("cloudflared")
        if not cloudflared:
            logger.warning("`cloudflared` binary not found in PATH; install it in Colab quickstart cell.")
            return False
        if self._tunnel_proc is not None and self._tunnel_proc.poll() is None:
            return True
        self._tunnel_proc = subprocess.Popen(
            [cloudflared, "tunnel", "--no-autoupdate", "run", "--token", token],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        time.sleep(0.5)
        return self._tunnel_proc.poll() is None

    def stop(self) -> None:
        self._stop_event.set()
        if self._tunnel_proc is not None and self._tunnel_proc.poll() is None:
            self._tunnel_proc.terminate()
            self._tunnel_proc.wait(timeout=5)
