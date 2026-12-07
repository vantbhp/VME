"""Lightweight OpenAI-Compatible API Server for VME-1.0 (16 GB VRAM, Looped Pass-2 + TurboQuant-3bit).

Exposes standard OpenAI endpoints so OpenWebUI, Continue, Cursor, LiteLLM, or the
`openai` Python SDK can call VME-1.0 with real Pass-1 / Pass-2 / Adaptive Depth Gate
and TurboQuant-3bit KV caching on a single 16 GB GPU (RTX 5060 16GB, RTX 4060 Ti 16GB, Colab T4):

  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions

Zero extra web framework dependencies required (pure Python stdlib `ThreadingHTTPServer`).

Usage:
    python -m scripts.serve_vme_openai \\
        --variant mixed-16gb-qat \\
        --loop-mode adaptive \\
        --turboquant-kv \\
        --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from scripts.load_vme_16gb import (
    DEFAULT_REPO_ID,
    VARIANT_SUBFOLDERS,
    generate_response,
    load_vme_model,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vme.serve_openai")


def extract_prompt_from_messages(messages: list[dict[str, Any]]) -> tuple[str | None, str]:
    """Extract optional system prompt and formatted user conversation from OpenAI messages."""
    system_parts: list[str] = []
    convo_parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).lower()
        content = msg.get("content", "")
        if isinstance(content, list):
            text_chunks = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            content_str = "\n".join(c for c in text_chunks if c)
        else:
            content_str = str(content)

        if role == "system":
            system_parts.append(content_str)
        elif role == "assistant":
            convo_parts.append(f"Trợ lý: {content_str}")
        else:
            convo_parts.append(content_str if len(messages) <= 2 else f"Người dùng: {content_str}")

    system_prompt = "\n".join(system_parts).strip() or None
    user_prompt = "\n\n".join(convo_parts).strip()
    return system_prompt, user_prompt


def build_openai_completion_payload(
    *,
    model_name: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Format `generate_response()` output into a standard OpenAI chat.completion payload."""
    prompt_tokens = int(result["prompt_tokens"])
    completion_tokens = int(result["completion_tokens"])
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:20]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result["text"]},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "vme_diagnostics": {
            "loop_mode": result.get("loop_mode"),
            "turboquant_kv": result.get("turboquant_kv"),
            "tokens_per_sec": result.get("tokens_per_sec"),
            "elapsed_sec": result.get("elapsed_sec"),
            "kv_memory_stats": result.get("kv_memory_stats"),
        },
    }


def create_server(
    *,
    model: Any,
    tokenizer: Any,
    model_name: str,
    default_loop_mode: str = "adaptive",
    default_turboquant_kv: bool = False,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a thread-safe OpenAI-compatible HTTP server wrapping a loaded VME-1.0 model."""
    infer_lock = threading.Lock()

    class VMEHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": model_name,
                        "loop_mode": default_loop_mode,
                        "turboquant_kv": default_turboquant_kv,
                    },
                )
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_name,
                                "object": "model",
                                "owned_by": "vantbhp",
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(content_len).decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}"}})
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "`messages` must be a non-empty list."}})
                return

            system_prompt, user_prompt = extract_prompt_from_messages(messages)
            max_new_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
            temperature = float(body.get("temperature", 0.0))
            loop_mode = str(body.get("loop_mode", default_loop_mode))
            turboquant_kv = bool(body.get("turboquant_kv", default_turboquant_kv))

            with infer_lock:
                res = generate_response(
                    model,
                    tokenizer,
                    user_prompt,
                    system_prompt=system_prompt,
                    loop_mode=loop_mode,
                    turboquant_kv=turboquant_kv,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )

            payload = build_openai_completion_payload(model_name=model_name, result=res)
            self._send_json(200, payload)

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.info("%s - " + fmt, self.address_string(), *args)

    return ThreadingHTTPServer((host, port), VMEHandler)


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenAI-compatible server for VME-1.0 (16 GB VRAM).")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--variant", choices=list(VARIANT_SUBFOLDERS), default="mixed-16gb-qat")
    parser.add_argument("--loop-mode", choices=["adaptive", "pass1", "pass2"], default="adaptive")
    parser.add_argument("--turboquant-kv", action="store_true")
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    model, tokenizer, _ = load_vme_model(
        args.repo_id,
        variant=args.variant,
        explicit_dtype=args.dtype,
    )
    model_name = f"vantbhp/VME-1.0:{args.variant}"
    server = create_server(
        model=model,
        tokenizer=tokenizer,
        model_name=model_name,
        default_loop_mode=args.loop_mode,
        default_turboquant_kv=args.turboquant_kv,
        host=args.host,
        port=args.port,
    )
    logger.info("Serving %s on http://%s:%d/v1/chat/completions", model_name, args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
