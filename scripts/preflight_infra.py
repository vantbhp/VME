"""Live read-only infrastructure preflight & safe local `.env` sync for VME-1.0.

Security invariants:
  - NEVER prints, logs, or writes any raw secret value to stdout/stderr or JSON reports.
  - Reads vault credentials safely in Python from `/Users/starrybooapp/Desktop/AISoloFounder`.
  - Verifies `.gitignore` excludes `.env` and `outputs/` before writing `.env`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

from architecture.modeling_vme_loop import inspect_gemma4_layout

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VAULT_DIR = Path("/Users/starrybooapp/Desktop/AISoloFounder")
DEFAULT_ENV_OUT = REPO_ROOT / ".env"
DEFAULT_REPORT_OUT = REPO_ROOT / "outputs" / "preflight_infra_report.json"

AZURE_FOUNDRY_HOST = "https://tien-ai-resource.services.ai.azure.com"
AZURE_PROJECT_URL = f"{AZURE_FOUNDRY_HOST}/api/projects/tien-ai"
TEACHER_1_MODEL_DEFAULT = "DeepSeek-V4.1-Flash-1017"
TEACHER_2_BASE_URL_DEFAULT = "https://flamo.aisolofounder.dev/v1"
TEACHER_2_MODEL_DEFAULT = "Qwen/Qwen4-35B-A3B"
CF_TUNNEL_NAME_DEFAULT = "colab-minitron-foundry"
CF_TUNNEL_HOSTNAME_DEFAULT = "minitron.aisolofounder.dev"

REQUIRED_VAULT_KEYS = (
    "HF_TOKEN",
    "AZURE_API_KEY",
    "FLAMO_VLLM_API_KEY",
    "CLOUDFLARE_API_TOKEN",
    "CLOUDFLARE_ACCOUNT_ID",
)


def mask_secret(value: str | None, *, keep_prefix: int = 0, keep_suffix: int = 4) -> str:
    """Return a masked representation without exposing secret material."""
    if not value:
        return "<missing>"
    s = value.strip()
    if len(s) <= keep_prefix + keep_suffix + 2:
        return "***"
    prefix = s[:keep_prefix] if keep_prefix > 0 else ""
    suffix = s[-keep_suffix:] if keep_suffix > 0 else ""
    return f"{prefix}***{suffix}"


def sanitize_value(obj: Any, secrets: list[str]) -> Any:
    """Recursively scrub any raw secret strings from a report structure."""
    if isinstance(obj, dict):
        return {k: sanitize_value(v, secrets) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_value(item, secrets) for item in obj]
    if isinstance(obj, str):
        out = obj
        for sec in secrets:
            if sec and len(sec) >= 6 and sec in out:
                out = out.replace(sec, "[REDACTED]")
        return out
    return obj


def check_gitignore_protection(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Verify `.gitignore` excludes `.env` and `outputs/`."""
    gi_path = repo_root / ".gitignore"
    if not gi_path.exists():
        return {"gitignore_exists": False, "ignores_env": False, "ignores_outputs": False}
    lines = [
        line.strip()
        for line in gi_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    ignores_env = any(line in {".env", "/.env"} for line in lines)
    ignores_outputs = any(line in {"outputs/", "outputs", "/outputs/", "/outputs"} for line in lines)
    return {
        "gitignore_exists": True,
        "ignores_env": ignores_env,
        "ignores_outputs": ignores_outputs,
        "protected": ignores_env and ignores_outputs,
    }


def load_vault_secrets(vault_dir: Path = DEFAULT_VAULT_DIR) -> tuple[dict[str, str], dict[str, Any]]:
    """Safely load credentials from `.env.vault` and fallback `.env*` files without printing values."""
    candidates: list[Path] = []
    primary = vault_dir / ".env.vault"
    secondary = vault_dir / "antigravity_config" / ".env.vault"
    if primary.is_file():
        candidates.append(primary)
    if secondary.is_file() and secondary not in candidates:
        candidates.append(secondary)

    if vault_dir.is_dir():
        for extra in sorted(vault_dir.rglob(".env*")):
            if (
                extra.is_file()
                and extra not in candidates
                and ".git" not in extra.parts
                and "node_modules" not in extra.parts
            ):
                candidates.append(extra)

    resolved: dict[str, str] = {}
    key_sources: dict[str, str] = {}
    scanned_files: list[str] = []

    for path in candidates:
        scanned_files.append(str(path))
        try:
            parsed = dotenv_values(path)
        except Exception:
            continue
        for k, v in parsed.items():
            if k in REQUIRED_VAULT_KEYS and k not in resolved and v and v.strip():
                resolved[k] = v.strip()
                key_sources[k] = str(path)

    meta = {
        "vault_dir": str(vault_dir),
        "scanned_files_count": len(scanned_files),
        "keys_present": {k: (k in resolved and bool(resolved[k])) for k in REQUIRED_VAULT_KEYS},
        "key_sources": key_sources,
    }
    return resolved, meta


def _timed_request(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
) -> tuple[httpx.Response | None, float, str | None]:
    t0 = time.perf_counter()
    try:
        resp = client.request(method, url, headers=headers, json=json_body)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return resp, latency_ms, None
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return None, latency_ms, f"{type(exc).__name__}: {exc}"


def _extract_layout_summary(config_json: dict[str, Any]) -> dict[str, Any]:
    """Inspect Gemma-4 config.json via `inspect_gemma4_layout` with resilient fallback."""
    text_cfg = config_json.get("text_config", config_json)
    num_layers = int(text_cfg.get("num_hidden_layers", 0) or 0)
    raw_layer_types = text_cfg.get("layer_types")

    default_layout_ok = False
    default_layout_error: str | None = None
    report_dict: dict[str, Any] | None = None

    try:
        layout = inspect_gemma4_layout(config_json, prelude_layers=12, core_layers=24, coda_layers=12)
        default_layout_ok = True
        report_dict = layout.to_dict()
    except Exception as exc:
        default_layout_error = str(exc)
        if num_layers > 0:
            # Run inspect_gemma4_layout without strict 12-24-12 / boundary failure to still extract layout
            p = max(1, num_layers // 4)
            c = max(1, num_layers // 2)
            d = max(0, num_layers - p - c)
            try:
                layout = inspect_gemma4_layout(
                    config_json,
                    prelude_layers=p,
                    core_layers=c,
                    coda_layers=d,
                    enforce_shared_kv_boundary=False,
                )
                report_dict = layout.to_dict()
            except Exception as inner_exc:
                default_layout_error = f"{default_layout_error} | fallback_error: {inner_exc}"

    return {
        "model_type": config_json.get("model_type"),
        "architectures": config_json.get("architectures"),
        "num_hidden_layers": num_layers,
        "hidden_size": text_cfg.get("hidden_size"),
        "num_attention_heads": text_cfg.get("num_attention_heads"),
        "num_key_value_heads": text_cfg.get("num_key_value_heads"),
        "num_kv_shared_layers": text_cfg.get("num_kv_shared_layers"),
        "layer_types_count": len(raw_layer_types) if isinstance(raw_layer_types, list) else None,
        "layer_types": raw_layer_types if isinstance(raw_layer_types, list) else None,
        "default_12_24_12_compatible": default_layout_ok,
        "default_12_24_12_error": default_layout_error,
        "layout_report": report_dict,
    }


def probe_huggingface(client: httpx.Client, hf_token: str | None) -> dict[str, Any]:
    if not hf_token:
        return {"status": "HF_TOKEN_NOT_FOUND"}

    headers = {"Authorization": f"Bearer {hf_token}"}
    result: dict[str, Any] = {}

    # 1. whoami-v2
    resp, lat, err = _timed_request(client, "GET", "https://huggingface.co/api/whoami-v2", headers=headers)
    if resp is not None and resp.status_code == 200:
        data = resp.json()
        result["whoami"] = {
            "http_status": resp.status_code,
            "latency_ms": lat,
            "username": data.get("name"),
            "type": data.get("type"),
            "orgs": [o.get("name") for o in data.get("orgs", []) if isinstance(o, dict)],
        }
    else:
        result["whoami"] = {
            "http_status": resp.status_code if resp is not None else None,
            "latency_ms": lat,
            "error": err or (resp.text[:200] if resp is not None else "no_response"),
        }

    # 2. Check requested google/gemma-4-12B
    target_model = "google/gemma-4-12B"
    resp_m, lat_m, err_m = _timed_request(
        client, "GET", f"https://huggingface.co/api/models/{target_model}", headers=headers
    )
    model_info: dict[str, Any] = {
        "model_id": target_model,
        "http_status": resp_m.status_code if resp_m is not None else None,
        "latency_ms": lat_m,
    }
    if resp_m is not None and resp_m.status_code == 200:
        mdata = resp_m.json()
        model_info["gated"] = mdata.get("gated")
        model_info["private"] = mdata.get("private")
        model_info["pipeline_tag"] = mdata.get("pipeline_tag")
    else:
        model_info["error"] = err_m or (resp_m.text[:200] if resp_m is not None else "no_response")
    result["requested_model"] = model_info

    # 3. Search existing Gemma 4 models under author=google
    discovered_ids: list[str] = []
    search_probes: list[dict[str, Any]] = []
    for search_q in ("gemma-4", "gemma"):
        url_s = f"https://huggingface.co/api/models?search={search_q}&author=google&limit=30"
        rs, ls, es = _timed_request(client, "GET", url_s, headers=headers)
        ids: list[str] = []
        if rs is not None and rs.status_code == 200:
            items = rs.json()
            if isinstance(items, list):
                ids = [str(it.get("id")) for it in items if isinstance(it, dict) and it.get("id")]
                if search_q == "gemma-4":
                    discovered_ids = ids
        search_probes.append(
            {
                "query": search_q,
                "http_status": rs.status_code if rs is not None else None,
                "latency_ms": ls,
                "count": len(ids),
                "model_ids": ids[:25],
                "error": es,
            }
        )
        if discovered_ids:
            break
    result["gemma4_search"] = search_probes

    # 4. Fetch config.json for google/gemma-4-12B (or first discovered gemma-4 model if target 404/401)
    candidates_for_config = [target_model]
    for mid in discovered_ids:
        if "gemma-4" in mid.lower() and mid not in candidates_for_config:
            candidates_for_config.append(mid)

    config_checks: list[dict[str, Any]] = []
    for mid in candidates_for_config[:4]:
        cfg_url = f"https://huggingface.co/{mid}/resolve/main/config.json"
        rc, lc, ec = _timed_request(client, "GET", cfg_url, headers=headers)
        entry: dict[str, Any] = {
            "model_id": mid,
            "http_status": rc.status_code if rc is not None else None,
            "latency_ms": lc,
        }
        if rc is not None and rc.status_code == 200:
            try:
                cfg_json = rc.json()
                entry["layout_inspection"] = _extract_layout_summary(cfg_json)
            except Exception as exc:
                entry["parse_error"] = str(exc)
            config_checks.append(entry)
            if mid == target_model:
                break
        else:
            entry["error"] = ec or (rc.text[:200] if rc is not None else "no_response")
            config_checks.append(entry)

    result["config_json_checks"] = config_checks
    return result


def probe_teacher_2(client: httpx.Client, api_key: str | None) -> tuple[dict[str, Any], str]:
    base_url = TEACHER_2_BASE_URL_DEFAULT.rstrip("/")
    if not api_key:
        return {"status": "FLAMO_VLLM_API_KEY_NOT_FOUND"}, TEACHER_2_MODEL_DEFAULT

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    resp_models, lat_models, err_models = _timed_request(client, "GET", f"{base_url}/models", headers=headers)

    models_list: list[str] = []
    models_section: dict[str, Any] = {
        "url": f"{base_url}/models",
        "http_status": resp_models.status_code if resp_models is not None else None,
        "latency_ms": lat_models,
    }
    if resp_models is not None and resp_models.status_code == 200:
        body = resp_models.json()
        models_list = [
            str(m.get("id")) for m in body.get("data", []) if isinstance(m, dict) and m.get("id")
        ]
        models_section["models"] = models_list
    else:
        models_section["error"] = err_models or (
            resp_models.text[:200] if resp_models is not None else "no_response"
        )

    chosen_model = models_list[0] if models_list else TEACHER_2_MODEL_DEFAULT
    payload = {
        "model": chosen_model,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 16,
        "temperature": 0.0,
    }
    resp_chat, lat_chat, err_chat = _timed_request(
        client, "POST", f"{base_url}/chat/completions", headers=headers, json_body=payload
    )
    chat_section: dict[str, Any] = {
        "url": f"{base_url}/chat/completions",
        "requested_model": chosen_model,
        "http_status": resp_chat.status_code if resp_chat is not None else None,
        "latency_ms": lat_chat,
    }
    if resp_chat is not None and resp_chat.status_code == 200:
        cdata = resp_chat.json()
        chat_section["returned_model"] = cdata.get("model")
        choices = cdata.get("choices", [])
        if choices and isinstance(choices[0], dict):
            chat_section["finish_reason"] = choices[0].get("finish_reason")
        chat_section["usage"] = cdata.get("usage")
    else:
        chat_section["error"] = err_chat or (
            resp_chat.text[:200] if resp_chat is not None else "no_response"
        )

    return {"models_probe": models_section, "chat_probe": chat_section}, chosen_model


def probe_teacher_1(
    client: httpx.Client, azure_api_key: str | None
) -> dict[str, Any]:
    if not azure_api_key:
        return {
            "status": "AZURE_API_KEY_NOT_FOUND",
            "verified_inference_url": None,
            "verified_auth_style": None,
            "probes": [],
        }

    candidate_urls = [
        f"{AZURE_FOUNDRY_HOST}/models/chat/completions?api-version=2024-05-01-preview",
        f"{AZURE_FOUNDRY_HOST}/openai/deployments/{TEACHER_1_MODEL_DEFAULT}/chat/completions?api-version=2024-06-01",
        f"{AZURE_FOUNDRY_HOST}/openai/v1/chat/completions",
        f"{AZURE_FOUNDRY_HOST}/api/projects/tien-ai/models/chat/completions?api-version=2024-05-01-preview",
    ]
    payload = {
        "model": TEACHER_1_MODEL_DEFAULT,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 16,
        "temperature": 0.0,
    }

    probes: list[dict[str, Any]] = []
    verified_url: str | None = None
    verified_auth: str | None = None

    auth_modes = [
        ("bearer", {"Authorization": f"Bearer {azure_api_key}", "Content-Type": "application/json"}),
        ("api-key", {"api-key": azure_api_key, "Content-Type": "application/json"}),
    ]

    for url in candidate_urls:
        for auth_style, headers in auth_modes:
            resp, lat, err = _timed_request(client, "POST", url, headers=headers, json_body=payload)
            status = resp.status_code if resp is not None else None
            entry: dict[str, Any] = {
                "url": url,
                "auth_style": auth_style,
                "http_status": status,
                "latency_ms": lat,
            }
            if resp is not None and 200 <= resp.status_code < 300:
                try:
                    cdata = resp.json()
                    entry["returned_model"] = cdata.get("model")
                    entry["usage"] = cdata.get("usage")
                except Exception:
                    pass
                if verified_url is None:
                    verified_url = url
                    verified_auth = auth_style
                probes.append(entry)
                break
            else:
                entry["error"] = err or (resp.text[:240] if resp is not None else "no_response")
                probes.append(entry)
                # Only retry with api-key header if auth failed (401/403)
                if status not in (401, 403):
                    break

    verified_openai_base_url: str | None = None
    for p in probes:
        if p.get("http_status") and 200 <= int(p["http_status"]) < 300:
            if str(p.get("url", "")).endswith("/openai/v1/chat/completions"):
                verified_url = str(p["url"])
                verified_auth = str(p.get("auth_style"))
                verified_openai_base_url = f"{AZURE_FOUNDRY_HOST}/openai/v1"
                break

    return {
        "status": "OK" if verified_url else "NO_WORKING_ENDPOINT_FOUND",
        "verified_inference_url": verified_url,
        "verified_openai_base_url": verified_openai_base_url,
        "verified_auth_style": verified_auth,
        "probes": probes,
    }


def probe_cloudflare_tunnel(
    client: httpx.Client,
    cf_api_token: str | None,
    cf_account_id: str | None,
    tunnel_name: str = CF_TUNNEL_NAME_DEFAULT,
) -> tuple[dict[str, Any], str | None]:
    if not cf_api_token or not cf_account_id:
        return {
            "status": "CLOUDFLARE_CREDENTIALS_MISSING",
            "tunnel_name": tunnel_name,
            "hostname": CF_TUNNEL_HOSTNAME_DEFAULT,
            "token_retrieved": False,
        }, None

    headers = {"Authorization": f"Bearer {cf_api_token}", "Content-Type": "application/json"}
    list_url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account_id}/cfd_tunnel?name={tunnel_name}"
    resp, lat, err = _timed_request(client, "GET", list_url, headers=headers)

    tunnel_obj: dict[str, Any] | None = None
    if resp is not None and resp.status_code == 200:
        body = resp.json()
        for item in body.get("result", []) or []:
            if isinstance(item, dict) and item.get("name") == tunnel_name and not item.get("deleted_at"):
                tunnel_obj = item
                break

    if tunnel_obj is None:
        return {
            "tunnel_name": tunnel_name,
            "hostname": CF_TUNNEL_HOSTNAME_DEFAULT,
            "list_http_status": resp.status_code if resp is not None else None,
            "list_latency_ms": lat,
            "status": "TUNNEL_NOT_FOUND",
            "token_retrieved": False,
            "error": err or (resp.text[:200] if resp is not None else "no_response"),
        }, None

    tunnel_id = str(tunnel_obj.get("id", ""))
    tunnel_status = str(tunnel_obj.get("status", "unknown"))
    connections = tunnel_obj.get("connections") or []

    token_url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account_id}/cfd_tunnel/{tunnel_id}/token"
    resp_tok, lat_tok, err_tok = _timed_request(client, "GET", token_url, headers=headers)
    tunnel_token: str | None = None
    if resp_tok is not None and resp_tok.status_code == 200:
        tok_val = resp_tok.json().get("result")
        if isinstance(tok_val, str) and tok_val.strip():
            tunnel_token = tok_val.strip()

    report = {
        "tunnel_name": tunnel_name,
        "hostname": CF_TUNNEL_HOSTNAME_DEFAULT,
        "tunnel_id_masked": mask_secret(tunnel_id, keep_prefix=4, keep_suffix=4),
        "live_status": tunnel_status,
        "active_connections": len(connections) if isinstance(connections, list) else 0,
        "list_http_status": resp.status_code,
        "list_latency_ms": lat,
        "token_http_status": resp_tok.status_code if resp_tok is not None else None,
        "token_latency_ms": lat_tok,
        "token_retrieved": bool(tunnel_token),
        "token_error": err_tok if not tunnel_token else None,
    }
    return report, tunnel_token


def write_local_env(
    env_path: Path,
    *,
    vault: dict[str, str],
    teacher_1_inference_url: str | None,
    teacher_1_openai_base_url: str | None,
    teacher_2_model: str,
    cf_tunnel_token: str | None,
) -> dict[str, bool]:
    """Write sanitized local `.env` file with all verified endpoints & tokens."""
    lines = [
        "# ==============================================================================",
        "# VME-1.0 Local Environment Configuration (auto-synced by scripts/preflight_infra.py)",
        "# Git-ignored via .gitignore. NEVER commit or expose raw tokens.",
        "# ==============================================================================",
        "",
        "# --- Hugging Face & Base Model ---",
        f"HF_TOKEN={vault.get('HF_TOKEN', '')}",
        "HF_PRIVATE_REPO=vantbhp/vme-1.0-checkpoints",
        "HF_PUBLIC_REPO=vantbhp/VME-1.0",
        "BASE_MODEL_ID=google/gemma-4-12B",
        "",
        "# --- Colab G4 Persistence & Cloudflare Tunnel ---",
        "COLAB_DRIVE_BACKUP_DIR=/content/drive/MyDrive/VME-1.0-Checkpoints",
        "COLAB_LOCAL_CHECKPOINT_DIR=/content/vme_checkpoints",
        f"CLOUDFLARE_TUNNEL_NAME={CF_TUNNEL_NAME_DEFAULT}",
        f"CLOUDFLARE_TUNNEL_HOSTNAME={CF_TUNNEL_HOSTNAME_DEFAULT}",
        f"CLOUDFLARE_TUNNEL_TOKEN={cf_tunnel_token or ''}",
        "",
        "# --- Data Factory: Council of 3 Teachers ---",
        f"TEACHER_1_NAME={TEACHER_1_MODEL_DEFAULT}",
        f"TEACHER_1_BASE_URL={AZURE_PROJECT_URL}",
        f"TEACHER_1_OPENAI_BASE_URL={teacher_1_openai_base_url or ''}",
        f"TEACHER_1_INFERENCE_URL={teacher_1_inference_url or ''}",
        f"TEACHER_1_API_KEY={vault.get('AZURE_API_KEY', '')}",
        f"TEACHER_1_MODEL={TEACHER_1_MODEL_DEFAULT}",
        "",
        "TEACHER_2_NAME=Qwen4-35B-A3B",
        f"TEACHER_2_BASE_URL={TEACHER_2_BASE_URL_DEFAULT}",
        f"TEACHER_2_API_KEY={vault.get('FLAMO_VLLM_API_KEY', '')}",
        f"TEACHER_2_MODEL={teacher_2_model}",
        "",
        "# Method A approved by Founder: offline vLLM batch inside H100 JupyterLab, no tunnel",
        "TEACHER_3_MODE=offline_batch_h100",
        "TEACHER_3_NAME=gpt-oss-120b",
        "TEACHER_3_MODEL=openai/gpt-oss-120b",
        "",
        "# --- Local SGK RAG Storage (Excluded by .gitignore) ---",
        "SGK_RAW_PDF_DIR=./data/sgk_pdfs",
        "SGK_RAG_DB_PATH=./data/sgk_rag/sgk_kntt_2025.sqlite3",
        "",
        "# --- Experiment Tracking (Optional) ---",
        "WANDB_API_KEY=",
        "WANDB_PROJECT=vme-1.0",
        "WANDB_MODE=offline",
        "",
    ]
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(lines), encoding="utf-8")
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass

    return {
        "env_file_written": env_path.is_file(),
        "hf_token_written": bool(vault.get("HF_TOKEN")),
        "teacher_1_api_key_written": bool(vault.get("AZURE_API_KEY")),
        "teacher_2_api_key_written": bool(vault.get("FLAMO_VLLM_API_KEY")),
        "cloudflare_tunnel_token_written": bool(cf_tunnel_token),
    }


def run_preflight(
    *,
    vault_dir: Path = DEFAULT_VAULT_DIR,
    env_out: Path = DEFAULT_ENV_OUT,
    report_out: Path = DEFAULT_REPORT_OUT,
    sync_env: bool = False,
    timeout: float = 15.0,
) -> dict[str, Any]:
    gitignore_status = check_gitignore_protection(REPO_ROOT)
    vault, vault_meta = load_vault_secrets(vault_dir)

    secret_values = list(vault.values())
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        hf_report = probe_huggingface(client, vault.get("HF_TOKEN"))
        t2_report, t2_model = probe_teacher_2(client, vault.get("FLAMO_VLLM_API_KEY"))
        t1_report = probe_teacher_1(client, vault.get("AZURE_API_KEY"))
        cf_report, cf_tunnel_token = probe_cloudflare_tunnel(
            client,
            vault.get("CLOUDFLARE_API_TOKEN"),
            vault.get("CLOUDFLARE_ACCOUNT_ID"),
        )

    if cf_tunnel_token:
        secret_values.append(cf_tunnel_token)

    env_sync_status: dict[str, Any] = {"synced": False}
    if sync_env:
        env_sync_status = {
            "synced": True,
            "env_path": str(env_out),
            **write_local_env(
                env_out,
                vault=vault,
                teacher_1_inference_url=t1_report.get("verified_inference_url"),
                teacher_1_openai_base_url=t1_report.get("verified_openai_base_url"),
                teacher_2_model=t2_model,
                cf_tunnel_token=cf_tunnel_token,
            ),
        }
        cf_report["token_written_to_env"] = env_sync_status["cloudflare_tunnel_token_written"]
    else:
        cf_report["token_written_to_env"] = False

    raw_report: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "gitignore_protection": gitignore_status,
        "vault_discovery": vault_meta,
        "env_sync": env_sync_status,
        "huggingface": hf_report,
        "teacher_1_azure_foundry": t1_report,
        "teacher_2_flamo_vllm": t2_report,
        "teacher_3": {"mode": "offline_batch_h100", "status": "CONFIGURED_OFFLINE_BATCH"},
        "cloudflare_tunnel": cf_report,
    }

    sanitized_report = sanitize_value(raw_report, secret_values)

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(
        json.dumps(sanitized_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return sanitized_report


def main() -> None:
    parser = argparse.ArgumentParser(description="VME-1.0 Infrastructure Preflight & Safe .env Sync")
    parser.add_argument("--vault-dir", type=Path, default=DEFAULT_VAULT_DIR)
    parser.add_argument("--env-out", type=Path, default=DEFAULT_ENV_OUT)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument("--sync-env", action="store_true", help="Populate local git-ignored .env")
    parser.add_argument("--timeout", type=float, default=15.0)
    args = parser.parse_args()

    report = run_preflight(
        vault_dir=args.vault_dir,
        env_out=args.env_out,
        report_out=args.report_out,
        sync_env=args.sync_env,
        timeout=args.timeout,
    )
    # Print ONLY sanitized summary
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
