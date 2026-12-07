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
import hmac
import inspect
import json
import logging
import threading
import time
import uuid
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from architecture.prompt_format import (
    OutputMode,
    build_system_instruction,
    sanitize_untrusted_text,
)
from scripts.load_vme_16gb import (
    DEFAULT_REPO_ID,
    VARIANT_SUBFOLDERS,
    generate_response,
    load_vme_model,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vme.serve_openai")

MAX_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB hard request body limit
DEFAULT_CORS_ORIGIN = "http://127.0.0.1:3000"
DEFAULT_MAX_TOKENS_CAP = 4096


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


def resolve_output_mode(body: dict[str, Any]) -> OutputMode:
    """Resolve `tutor` (default) vs `json_rubric` from body `output_mode` or OpenAI `response_format`."""
    explicit = body.get("output_mode")
    if explicit is not None:
        val = str(explicit).strip().lower()
        if val in ("tutor", "json_rubric"):
            return val  # type: ignore[return-value]
        raise ValueError(f"Unsupported output_mode '{explicit}'. Expected 'tutor' or 'json_rubric'.")

    resp_fmt = body.get("response_format")
    if isinstance(resp_fmt, dict):
        fmt_type = str(resp_fmt.get("type", "text")).strip().lower()
        if fmt_type in ("json_object", "json_schema"):
            return "json_rubric"
        if fmt_type == "text":
            return "tutor"
        raise ValueError(f"Unsupported response_format.type '{fmt_type}'.")
    return "tutor"


def clamp_max_tokens(raw_value: Any, *, max_tokens_cap: int = DEFAULT_MAX_TOKENS_CAP, default: int = 256) -> int:
    """Parse and clamp requested `max_tokens`/`max_completion_tokens` to `[1, max_tokens_cap]`."""
    if raw_value is None:
        val = default
    else:
        val = int(raw_value)
    if val <= 0:
        val = default
    return max(1, min(val, int(max_tokens_cap)))


def is_bearer_authorized(auth_header: str | None, expected_api_key: str | None) -> bool:
    """Constant-time Bearer token check when `expected_api_key` is configured."""
    if not expected_api_key:
        return True
    if not auth_header:
        return False
    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    return hmac.compare_digest(parts[1].strip(), expected_api_key)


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


def iter_openai_sse_chunks(
    *,
    model_name: str,
    result: dict[str, Any],
    include_usage: bool = False,
    chunk_size: int = 24,
) -> Iterator[dict[str, Any]]:
    """Yield OpenAI `chat.completion.chunk` dicts for SSE streaming."""
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
    created = int(time.time())
    yield {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
    }
    text = str(result.get("text", ""))
    step = max(1, int(chunk_size))
    for i in range(0, len(text), step):
        yield {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": {"content": text[i : i + step]}, "finish_reason": None}],
        }
    yield {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    if include_usage:
        prompt_tokens = int(result["prompt_tokens"])
        completion_tokens = int(result["completion_tokens"])
        yield {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }


def _invoke_generate_response(
    model: Any,
    tokenizer: Any,
    user_prompt: str,
    *,
    system_prompt: str,
    output_mode: OutputMode,
    rag_context: Any,
    loop_mode: str,
    turboquant_kv: bool,
    max_new_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    """Call `generate_response` while supporting both VME-1.1 kwargs and minimal test doubles."""
    kwargs: dict[str, Any] = {
        "system_prompt": system_prompt,
        "loop_mode": loop_mode,
        "turboquant_kv": turboquant_kv,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
    }
    sig = inspect.signature(generate_response)
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_varkw or "output_mode" in sig.parameters:
        kwargs["output_mode"] = output_mode
    if rag_context is not None and (accepts_varkw or "rag_context" in sig.parameters):
        kwargs["rag_context"] = rag_context
    return generate_response(model, tokenizer, user_prompt, **kwargs)


def create_server(
    *,
    model: Any,
    tokenizer: Any,
    model_name: str,
    default_loop_mode: str = "adaptive",
    default_turboquant_kv: bool = False,
    host: str = "127.0.0.1",
    port: int = 8000,
    cors_origin: str = DEFAULT_CORS_ORIGIN,
    api_key: str | None = None,
    max_tokens_cap: int = DEFAULT_MAX_TOKENS_CAP,
    max_body_bytes: int = MAX_BODY_BYTES,
) -> ThreadingHTTPServer:
    """Create a thread-safe hardened OpenAI-compatible HTTP server wrapping a loaded VME model."""
    infer_lock = threading.Lock()
    effective_cors = cors_origin.strip() or DEFAULT_CORS_ORIGIN
    effective_max_body = max(1, int(max_body_bytes))
    effective_max_tokens = max(1, int(max_tokens_cap))

    class VMEHandler(BaseHTTPRequestHandler):
        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", effective_cors)
            if effective_cors != "*":
                self.send_header("Vary", "Origin")

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(raw)

        def _require_auth(self) -> bool:
            if is_bearer_authorized(self.headers.get("Authorization"), api_key):
                return True
            self._send_json(
                401,
                {"error": {"message": "Missing or invalid Bearer API key.", "type": "authentication_error"}},
            )
            return False

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors_headers()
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
                if not self._require_auth():
                    return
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

            if not self._require_auth():
                return

            raw_len_hdr = self.headers.get("Content-Length")
            try:
                content_len = int(raw_len_hdr) if raw_len_hdr is not None else 0
            except ValueError:
                self._send_json(400, {"error": {"message": "Invalid Content-Length header."}})
                return

            if content_len < 0:
                self._send_json(400, {"error": {"message": "Negative Content-Length is invalid."}})
                return
            if content_len > effective_max_body:
                self._send_json(
                    413,
                    {
                        "error": {
                            "message": f"Request body size {content_len} exceeds max allowed {effective_max_body} bytes.",
                            "type": "invalid_request_error",
                        }
                    },
                )
                return

            try:
                raw_bytes = self.rfile.read(content_len)
                body = json.loads(raw_bytes.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}"}})
                return

            if not isinstance(body, dict):
                self._send_json(400, {"error": {"message": "Request body must be a JSON object."}})
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "`messages` must be a non-empty list."}})
                return

            try:
                output_mode = resolve_output_mode(body)
                requested_max = body.get("max_tokens")
                if requested_max is None:
                    requested_max = body.get("max_completion_tokens")
                max_new_tokens = clamp_max_tokens(requested_max, max_tokens_cap=effective_max_tokens)
                temperature = float(body.get("temperature", 0.0))
            except (TypeError, ValueError) as exc:
                self._send_json(400, {"error": {"message": f"Invalid request parameter: {exc}"}})
                return

            client_system_prompt, user_prompt = extract_prompt_from_messages(messages)
            locked_system_prompt = build_system_instruction(
                custom_system=client_system_prompt,
                output_mode=output_mode,
                lock_core_policy=True,
            )
            rag_context = body.get("rag_context")
            if isinstance(rag_context, str):
                rag_context = sanitize_untrusted_text(rag_context) or None

            loop_mode = str(body.get("loop_mode", default_loop_mode))
            turboquant_kv = bool(body.get("turboquant_kv", default_turboquant_kv))
            stream = bool(body.get("stream", False))

            with infer_lock:
                res = _invoke_generate_response(
                    model,
                    tokenizer,
                    user_prompt,
                    system_prompt=locked_system_prompt,
                    output_mode=output_mode,
                    rag_context=rag_context,
                    loop_mode=loop_mode,
                    turboquant_kv=turboquant_kv,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )

            if stream:
                stream_opts = body.get("stream_options")
                include_usage = isinstance(stream_opts, dict) and bool(stream_opts.get("include_usage", False))
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self._send_cors_headers()
                self.end_headers()
                for chunk in iter_openai_sse_chunks(
                    model_name=model_name,
                    result=res,
                    include_usage=include_usage,
                ):
                    line = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            payload = build_openai_completion_payload(model_name=model_name, result=res)
            self._send_json(200, payload)

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.info("%s - " + fmt, self.address_string(), *args)

    return ThreadingHTTPServer((host, port), VMEHandler)


def main() -> int:
    parser = argparse.ArgumentParser(description="Hardened OpenAI-compatible server for VME-1.1 (16 GB VRAM).")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--variant", choices=list(VARIANT_SUBFOLDERS), default="mixed-16gb-qat")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--loop-mode", choices=["adaptive", "pass1", "pass2"], default="adaptive")
    parser.add_argument("--turboquant-kv", action="store_true")
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--cors-origin",
        default=DEFAULT_CORS_ORIGIN,
        help="Allowed Access-Control-Allow-Origin (default http://127.0.0.1:3000; pass '*' explicitly if needed).",
    )
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key for /v1/* endpoints.")
    parser.add_argument("--max-tokens-cap", type=int, default=DEFAULT_MAX_TOKENS_CAP)
    args = parser.parse_args()

    model, tokenizer, _ = load_vme_model(
        args.repo_id,
        variant=args.variant,
        explicit_dtype=args.dtype,
    )
    model_name = args.model_name or f"vantbhp/VME-1.1:{args.variant}"
    server = create_server(
        model=model,
        tokenizer=tokenizer,
        model_name=model_name,
        default_loop_mode=args.loop_mode,
        default_turboquant_kv=args.turboquant_kv,
        host=args.host,
        port=args.port,
        cors_origin=args.cors_origin,
        api_key=args.api_key,
        max_tokens_cap=args.max_tokens_cap,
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
