#!/usr/bin/env python3
"""Live Apple Metal / CUDA Parity & Benchmark Suite for Unified Native llama.cpp VME Looped Core.

Supports both `gemma4` (12-24-12, VME-1.0 / VME-1.1) and `mistral3` (10-20-10, VME-LTF-Large-1.0).

Verifies and measures:
  1. Exact 1-pass backward compatibility:
       unpatched GGUF == Looped GGUF (--vme-loops 1) == Looped GGUF (LLAMA_VME_LOOPS=1)
  2. Step-0 Zero-Init mathematical identity (-ngl 99 -ub 512):
       Looped GGUF (--vme-loops 2 --override-kv {arch}.vme.loop_alpha=float:0.0) == 1-pass
  3. Live 2-pass Looped Core (`--vme-loops 2` and `LLAMA_VME_LOOPS=2`):
       - Real Pass-1 vs Pass-2 logprob shift (bounded, non-zero when |alpha| > 0; zero when alpha == 0)
       - Multi-prompt Vietnamese GDPT-2018 generation (greedy) via both `/completion` and
         `/v1/chat/completions` (testing embedded `tokenizer.chat_template` when present)
       - Zero repetition collapse, zero CJK leakage, zero NaN/crash
       - Measured prompt eval (`pp tok/s`) and token generation (`tg tok/s`) for 1-pass vs 2-pass
       - Exact `--vme-loops 2` vs `LLAMA_VME_LOOPS=2` parity
  4. Real `llama-perplexity` 1-pass vs 2-pass check on Vietnamese educational text.

Writes complete measured report JSON to `--output-json` (default: `outputs/vme11_looped_gguf_parity.json`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

SUPPORTED_ARCHES: tuple[str, ...] = ("gemma4", "mistral3")

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

VIETNAMESE_TEST_PROMPTS: list[dict[str, str]] = [
    {
        "id": "math_quadratic",
        "subject": "Toán học",
        "user": "Giải chi tiết phương trình bậc hai: x^2 - 5x + 6 = 0 và kiểm tra lại nghiệm.",
    },
    {
        "id": "physics_newton",
        "subject": "Vật lí",
        "user": "Một vật khối lượng 2 kg chịu tác dụng của hợp lực không đổi 10 N trên mặt phẳng ngang không ma sát. Tính gia tốc và quãng đường vật đi được sau 4 giây kể từ trạng thái nghỉ.",
    },
    {
        "id": "geo_sovereignty",
        "subject": "Địa lí",
        "user": "Trình bày vị trí địa lí và khẳng định chủ quyền của Việt Nam đối với hai quần đảo Hoàng Sa và Trường Sa.",
    },
    {
        "id": "socratic_chemistry",
        "subject": "Hóa học",
        "user": "Viết phương trình hóa học khi cho sắt (Fe) tác dụng với dung dịch axit clohiđric (HCl) và giải thích hiện tượng quan sát được.",
    },
]

VIETNAMESE_PPL_CORPUS = (
    "Chương trình Giáo dục phổ thông 2018 của Việt Nam định hướng phát triển phẩm chất và năng lực "
    "cho học sinh ở tất cả các môn học. Trong môn Toán học, học sinh rèn luyện tư duy logic, lập luận "
    "chặt chẽ và khả năng giải quyết vấn đề thực tiễn thông qua đại số, giải tích, hình học và xác suất "
    "thống kê. Ví dụ, với phương trình bậc hai ax^2 + bx + c = 0 (a khác 0), biệt thức delta bằng b^2 - 4ac "
    "quyết định số nghiệm thực của phương trình. Khi delta lớn hơn 0, phương trình có hai nghiệm phân biệt "
    "x1 = (-b + căn bậc hai của delta) / (2a) và x2 = (-b - căn bậc hai của delta) / (2a).\n\n"
    "Trong môn Vật lí, định luật II Newton khẳng định gia tốc của một vật cùng hướng với hợp lực tác dụng "
    "lên vật và có độ lớn tỉ lệ thuận với độ lớn của hợp lực, tỉ lệ nghịch với khối lượng của vật: F = m * a. "
    "Định luật bảo toàn cơ năng áp dụng khi vật chỉ chịu tác dụng của lực thế như trọng lực hoặc lực đàn hồi, "
    "khi đó tổng động năng và thế năng của hệ luôn không đổi theo thời gian.\n\n"
    "Trong môn Địa lí, Việt Nam nằm ở rìa phía đông bán đảo Đông Dương, giáp Biển Đông rộng lớn với đường "
    "bờ biển dài hơn 3.260 km cùng hàng nghìn đảo lớn nhỏ, trong đó có hai quần đảo Hoàng Sa và Trường Sa "
    "thuộc chủ quyền không thể tách rời của Việt Nam. Khí hậu nhiệt đới ẩm gió mùa tạo điều kiện phát triển "
    "nền nông nghiệp đa dạng với các vùng chuyên canh lúa gạo ở đồng bằng sông Hồng và đồng bằng sông Cửu Long.\n\n"
    "Trong môn Hóa học, phản ứng oxi hóa - khử là phản ứng hóa học trong đó có sự thay đổi số oxi hóa của "
    "ít nhất một nguyên tố hóa học. Quá trình nhường electron là quá trình oxi hóa, còn quá trình nhận electron "
    "là quá trình khử. Khi cân bằng phương trình theo phương pháp thăng bằng electron, tổng số electron chất "
    "khử nhường phải luôn bằng tổng số electron chất oxi hóa nhận.\n"
) * 3


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _detect_repetition_collapse(text: str) -> dict[str, Any]:
    words = text.split()
    max_4gram_count = 0
    if len(words) >= 8:
        ngrams = Counter(tuple(words[i : i + 4]) for i in range(len(words) - 3))
        max_4gram_count = max(ngrams.values()) if ngrams else 0
    # Check character-run collapse (e.g. same substring repeated >= 6 times consecutively)
    char_run = bool(re.search(r"(.{2,24}?)\1{5,}", text))
    # Check special-token collapse
    special_collapse = bool(re.search(r"(<[^>]{1,24}>)\1{3,}", text))
    collapsed = (max_4gram_count >= 6) or char_run or special_collapse
    return {
        "collapsed": collapsed,
        "max_4gram_repeats": int(max_4gram_count),
        "char_run_collapse": char_run,
        "special_token_collapse": special_collapse,
    }


def _count_cjk(text: str) -> int:
    return len(CJK_RE.findall(text))


def _format_gemma_turn_prompt(user_text: str) -> str:
    return f"<start_of_turn>user\n{user_text}<end_of_turn>\n<start_of_turn>model\n"


def _format_mistral3_turn_prompt(user_text: str) -> str:
    return f"[INST]{user_text}[/INST]"


def _format_turn_prompt(user_text: str, arch: str) -> str:
    if arch == "gemma4":
        return _format_gemma_turn_prompt(user_text)
    if arch == "mistral3":
        return _format_mistral3_turn_prompt(user_text)
    raise ValueError(f"Unsupported architecture for prompt formatting: {arch!r}")


def _stop_tokens_for_arch(arch: str) -> list[str]:
    if arch == "gemma4":
        return ["<end_of_turn>", "<eos>", "<turn|>"]
    if arch == "mistral3":
        return ["</s>", "[/INST]"]
    return ["</s>", "<eos>"]


def _compare_top_logprobs(
    probs_a: list[dict[str, Any]],
    probs_b: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare first-step top-K logprobs returned by llama-server `/completion` (`n_probs`)."""
    if not probs_a or not probs_b:
        return {"compared_tokens": 0, "max_abs_logprob_diff": None, "mean_abs_logprob_diff": None}

    step_a = probs_a[0].get("top_logprobs") or probs_a[0].get("probs") or []
    step_b = probs_b[0].get("top_logprobs") or probs_b[0].get("probs") or []

    def _to_map(items: list[dict[str, Any]]) -> dict[int, float]:
        out: dict[int, float] = {}
        for item in items:
            tid = item.get("id")
            if tid is None:
                continue
            if "logprob" in item:
                out[int(tid)] = float(item["logprob"])
            elif "prob" in item:
                out[int(tid)] = math.log(max(float(item["prob"]), 1e-12))
        return out

    map_a = _to_map(step_a)
    map_b = _to_map(step_b)
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    top1_a = probs_a[0].get("id")
    top1_b = probs_b[0].get("id")
    if not common:
        return {
            "compared_tokens": 0,
            "top1_id_a": top1_a,
            "top1_id_b": top1_b,
            "top1_match": top1_a == top1_b,
            "max_abs_logprob_diff": None,
            "mean_abs_logprob_diff": None,
        }
    diffs = [abs(map_a[tid] - map_b[tid]) for tid in common]
    return {
        "compared_tokens": len(common),
        "top1_id_a": top1_a,
        "top1_id_b": top1_b,
        "top1_match": top1_a == top1_b,
        "max_abs_logprob_diff": float(max(diffs)),
        "mean_abs_logprob_diff": float(sum(diffs) / len(diffs)),
    }


class ManagedLlamaServer:
    """Context manager launching `llama-server` on an ephemeral localhost port."""

    def __init__(
        self,
        server_bin: Path,
        model_path: Path,
        *,
        arch: str = "gemma4",
        extra_args: list[str] | None = None,
        env_overrides: dict[str, str] | None = None,
        ctx_size: int = 2048,
        ubatch_size: int = 512,
        n_gpu_layers: int = 99,
    ) -> None:
        self.server_bin = server_bin
        self.model_path = model_path
        self.arch = arch
        self.extra_args = list(extra_args or [])
        self.env_overrides = dict(env_overrides or {})
        self.ctx_size = ctx_size
        self.ubatch_size = ubatch_size
        self.n_gpu_layers = n_gpu_layers
        self.port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen[str] | None = None
        self.log_file: Any = None
        self.log_path: Path | None = None

    def __enter__(self) -> "ManagedLlamaServer":
        env = os.environ.copy()
        env.pop("LLAMA_VME_LOOPS", None)
        env.update(self.env_overrides)

        cmd = [
            str(self.server_bin),
            "-m",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-ngl",
            str(self.n_gpu_layers),
            "-c",
            str(self.ctx_size),
            "-b",
            str(self.ubatch_size),
            "-ub",
            str(self.ubatch_size),
            "--no-webui",
            "--verbose",
            *self.extra_args,
        ]

        tmp = tempfile.NamedTemporaryFile(mode="w+", prefix="vme_llama_srv_", suffix=".log", delete=False)
        self.log_file = tmp
        self.log_path = Path(tmp.name)

        self.proc = subprocess.Popen(
            cmd,
            stdout=tmp,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
        )

        deadline = time.time() + 180.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                log_tail = self.read_log_tail(60)
                raise RuntimeError(
                    f"llama-server exited prematurely with code {self.proc.returncode}:\n{log_tail}"
                )
            try:
                health = _http_json(f"{self.base_url}/health", timeout=2.0)
                if health.get("status") == "ok":
                    return self
            except Exception:
                pass
            time.sleep(0.25)

        log_tail = self.read_log_tail(60)
        self.__exit__(None, None, None)
        raise TimeoutError(f"Timed out waiting for llama-server /health:\n{log_tail}")

    def read_log_tail(self, n_lines: int = 40) -> str:
        if self.log_path is None or not self.log_path.is_file():
            return ""
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n_lines:])

    def read_full_log(self) -> str:
        if self.log_path is None or not self.log_path.is_file():
            return ""
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def completion(
        self,
        prompt: str,
        *,
        n_predict: int = 128,
        n_probs: int = 16,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        payload = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": temperature,
            "top_k": 40,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "seed": seed,
            "n_probs": n_probs,
            "cache_prompt": False,
            "stop": _stop_tokens_for_arch(self.arch),
        }
        return _http_json(f"{self.base_url}/completion", payload=payload, timeout=180.0)

    def chat_completion(
        self,
        user_text: str,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": "Bạn là gia sư AI giáo dục phổ thông Việt Nam VME. Trả lời chính xác bằng tiếng Việt chuẩn, không chèn ký tự Hán tự.",
                },
                {"role": "user", "content": user_text},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "repeat_penalty": 1.0,
        }
        return _http_json(f"{self.base_url}/v1/chat/completions", payload=payload, timeout=180.0)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        if self.log_file is not None:
            try:
                self.log_file.close()
            except Exception:
                pass
        if self.log_path is not None and self.log_path.is_file():
            try:
                self.log_path.unlink()
            except Exception:
                pass


def _run_perplexity(
    ppl_bin: Path,
    model_path: Path,
    corpus_file: Path,
    *,
    vme_loops: int,
    ctx_size: int = 512,
    chunks: int = 2,
    n_gpu_layers: int = 99,
) -> dict[str, Any]:
    cmd = [
        str(ppl_bin),
        "-m",
        str(model_path),
        "-f",
        str(corpus_file),
        "--vme-loops",
        str(vme_loops),
        "-ngl",
        str(n_gpu_layers),
        "-c",
        str(ctx_size),
        "-b",
        str(ctx_size),
        "-ub",
        str(ctx_size),
        "--chunks",
        str(chunks),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
    elapsed_s = time.perf_counter() - t0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", combined)
    ppl = float(m.group(1)) if m else None
    ppl_err = float(m.group(2)) if m else None
    return {
        "exit_code": int(proc.returncode),
        "vme_loops": int(vme_loops),
        "ppl": ppl,
        "ppl_stderr": ppl_err,
        "elapsed_seconds": round(elapsed_s, 3),
    }


def _read_gguf_vme_metadata(gguf_path: Path, llama_cpp_dir: Path) -> dict[str, Any]:
    gguf_py = llama_cpp_dir / "gguf-py"
    if gguf_py.is_dir() and str(gguf_py) not in sys.path:
        sys.path.insert(0, str(gguf_py))
    import gguf  # type: ignore[import-not-found]

    reader = gguf.GGUFReader(str(gguf_path), mode="r")
    arch = str(reader.get_field("general.architecture").contents())
    loop_start_f = reader.get_field(f"{arch}.vme.loop_start")
    loop_end_f = reader.get_field(f"{arch}.vme.loop_end")
    loop_alpha_f = reader.get_field(f"{arch}.vme.loop_alpha")
    chat_tpl_f = reader.get_field("tokenizer.chat_template")
    norm_tensors = [t for t in reader.tensors if t.name == "vme.loop_norm.weight"]
    norm_info: dict[str, Any] = {"present": bool(norm_tensors)}
    if norm_tensors:
        t = norm_tensors[0]
        norm_info.update(
            {
                "shape": [int(x) for x in t.shape],
                "tensor_type": int(t.tensor_type),
                "n_bytes": int(t.n_bytes),
                "min": float(t.data.min()),
                "max": float(t.data.max()),
                "mean": float(t.data.mean()),
            }
        )
    return {
        "path": str(gguf_path),
        "size_bytes": int(gguf_path.stat().st_size),
        "arch": arch,
        "block_count": int(reader.get_field(f"{arch}.block_count").contents()),
        "embedding_length": int(reader.get_field(f"{arch}.embedding_length").contents()),
        "tensor_count": len(reader.tensors),
        "vme_loop_start": int(loop_start_f.contents()) if loop_start_f else None,
        "vme_loop_end": int(loop_end_f.contents()) if loop_end_f else None,
        "vme_loop_alpha": float(loop_alpha_f.contents()) if loop_alpha_f else None,
        "vme_loop_tanh_alpha": float(math.tanh(float(loop_alpha_f.contents()))) if loop_alpha_f else None,
        "chat_template_present": chat_tpl_f is not None,
        "vme_loop_norm": norm_info,
    }


def _collect_hardware_info(llama_cpp_dir: Path) -> dict[str, Any]:
    cpu_brand = platform.processor()
    mem_bytes = 0
    try:
        cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    except Exception:
        pass
    git_rev = "unknown"
    try:
        git_rev = subprocess.check_output(
            ["git", "-C", str(llama_cpp_dir), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        pass
    backend = "Apple Metal (MTL0)" if platform.system() == "Darwin" else "CUDA / CPU"
    return {
        "cpu_brand": cpu_brand,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "ram_gib": round(mem_bytes / (1024**3), 2) if mem_bytes else None,
        "llama_cpp_base_commit": git_rev,
        "backend": backend,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify native llama.cpp VME Looped Core parity for gemma4 or mistral3 GGUFs."
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=Path("/Volumes/AISoloFounder_1TB/vme_gguf_work/llama.cpp"),
    )
    parser.add_argument(
        "--unpatched-gguf",
        type=Path,
        default=Path("/Volumes/AISoloFounder_1TB/vme_gguf_work/gguf_out/VME-1.0-Q4_K_M.gguf"),
    )
    parser.add_argument(
        "--looped-gguf",
        type=Path,
        default=Path("/Volumes/AISoloFounder_1TB/vme_gguf_work/llama.cpp/build/vme_poc/VME-1.0-Q4_K_M-Looped.gguf"),
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=("auto", *SUPPORTED_ARCHES),
        default="auto",
        help="Architecture to verify (`auto` reads `general.architecture` from --looped-gguf).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/Users/starrybooapp/Desktop/ASFVME/VME-1.0/outputs/vme11_looped_gguf_parity.json"),
    )
    parser.add_argument("--n-predict", type=int, default=160)
    parser.add_argument("--ctx-size", type=int, default=2048)
    parser.add_argument("--ubatch-size", type=int, default=512)
    parser.add_argument("--n-gpu-layers", type=int, default=99)
    parser.add_argument("--skip-chat-check", action="store_true", help="Skip /v1/chat/completions check.")
    parser.add_argument("--skip-perplexity", action="store_true", help="Skip llama-perplexity check.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bin_dir = args.llama_cpp_dir / "build" / "bin"
    server_bin = bin_dir / "llama-server"
    ppl_bin = bin_dir / "llama-perplexity"

    required_files = [server_bin, args.unpatched_gguf, args.looped_gguf]
    if not args.skip_perplexity:
        required_files.append(ppl_bin)
    for p in required_files:
        if not p.is_file():
            raise FileNotFoundError(f"Required file not found: {p}")

    looped_meta = _read_gguf_vme_metadata(args.looped_gguf, args.llama_cpp_dir)
    arch = str(looped_meta["arch"])
    if args.arch == "auto":
        if arch not in SUPPORTED_ARCHES:
            raise ValueError(f"Unsupported GGUF architecture {arch!r}; expected one of {SUPPORTED_ARCHES}")
    elif arch != args.arch:
        raise ValueError(f"Expected `--arch {args.arch}`, but looped GGUF has `general.architecture == {arch!r}`")

    n_phys = int(looped_meta["block_count"])
    loop_start = int(looped_meta["vme_loop_start"] or 0)
    loop_end = int(looped_meta["vme_loop_end"] or 0)
    n_core = max(0, loop_end - loop_start)
    effective_layers_2pass = n_phys + n_core
    theoretical_layer_ratio = round(effective_layers_2pass / n_phys, 4) if n_phys > 0 else None
    vme_alpha = looped_meta["vme_loop_alpha"]
    is_zero_init_ckpt = vme_alpha is None or abs(float(vme_alpha)) <= 1e-6

    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arch": arch,
        "hardware": _collect_hardware_info(args.llama_cpp_dir),
        "looped_gguf_metadata": looped_meta,
        "unpatched_gguf_path": str(args.unpatched_gguf),
        "unpatched_gguf_size_bytes": int(args.unpatched_gguf.stat().st_size),
    }

    parity_prompt = _format_turn_prompt(VIETNAMESE_TEST_PROMPTS[0]["user"], arch)

    # ------------------------------------------------------------------
    # 1. Unpatched 1-pass baseline
    # ------------------------------------------------------------------
    print(f"[1/5] Running unpatched 1-pass baseline ({arch})...", flush=True)
    with ManagedLlamaServer(
        server_bin,
        args.unpatched_gguf,
        arch=arch,
        ctx_size=args.ctx_size,
        ubatch_size=args.ubatch_size,
        n_gpu_layers=args.n_gpu_layers,
    ) as srv:
        unpatched_res = srv.completion(parity_prompt, n_predict=args.n_predict, n_probs=16, temperature=0.0, seed=42)
        unpatched_all: dict[str, dict[str, Any]] = {}
        for item in VIETNAMESE_TEST_PROMPTS:
            prompt_s = _format_turn_prompt(item["user"], arch)
            unpatched_all[item["id"]] = srv.completion(
                prompt_s, n_predict=args.n_predict, n_probs=16, temperature=0.0, seed=42
            )

    # ------------------------------------------------------------------
    # 2. Looped GGUF with --vme-loops 1 AND LLAMA_VME_LOOPS=1
    # ------------------------------------------------------------------
    print(f"[2/5] Running Looped GGUF --vme-loops 1 & LLAMA_VME_LOOPS=1 ({arch})...", flush=True)
    with ManagedLlamaServer(
        server_bin,
        args.looped_gguf,
        arch=arch,
        extra_args=["--vme-loops", "1"],
        ctx_size=args.ctx_size,
        ubatch_size=args.ubatch_size,
        n_gpu_layers=args.n_gpu_layers,
    ) as srv:
        loop1_cli_res = srv.completion(parity_prompt, n_predict=args.n_predict, n_probs=16, temperature=0.0, seed=42)
        loop1_log_has_active1 = "active_loops = 1" in srv.read_full_log()

    with ManagedLlamaServer(
        server_bin,
        args.looped_gguf,
        arch=arch,
        env_overrides={"LLAMA_VME_LOOPS": "1"},
        ctx_size=args.ctx_size,
        ubatch_size=args.ubatch_size,
        n_gpu_layers=args.n_gpu_layers,
    ) as srv:
        loop1_env_res = srv.completion(parity_prompt, n_predict=args.n_predict, n_probs=16, temperature=0.0, seed=42)
        loop1_env_log_has_active1 = "active_loops = 1" in srv.read_full_log()

    one_pass_vs_unpatched_probs = _compare_top_logprobs(
        unpatched_res.get("completion_probabilities", []),
        loop1_cli_res.get("completion_probabilities", []),
    )
    one_pass_cli_vs_env_probs = _compare_top_logprobs(
        loop1_cli_res.get("completion_probabilities", []),
        loop1_env_res.get("completion_probabilities", []),
    )
    report["one_pass_backward_compatibility"] = {
        "cli_flag_active_loops_1_logged": loop1_log_has_active1,
        "env_var_active_loops_1_logged": loop1_env_log_has_active1,
        "unpatched_vs_loop1_cli_exact_text_match": unpatched_res["content"] == loop1_cli_res["content"],
        "unpatched_vs_loop1_env_exact_text_match": unpatched_res["content"] == loop1_env_res["content"],
        "unpatched_vs_loop1_cli_logprobs": one_pass_vs_unpatched_probs,
        "loop1_cli_vs_env_logprobs": one_pass_cli_vs_env_probs,
        "timings_unpatched": unpatched_res.get("timings", {}),
        "timings_loop1_cli": loop1_cli_res.get("timings", {}),
    }

    # ------------------------------------------------------------------
    # 3. Step-0 Zero-Init Identity Proof (2-pass with alpha=0.0, -ub 512)
    # ------------------------------------------------------------------
    override_kv_arg = f"{arch}.vme.loop_alpha=float:0.0"
    print(f"[3/5] Running Step-0 zero-init identity proof ({override_kv_arg}, -ub {args.ubatch_size})...", flush=True)
    with ManagedLlamaServer(
        server_bin,
        args.looped_gguf,
        arch=arch,
        extra_args=["--vme-loops", "2", "--override-kv", override_kv_arg],
        ctx_size=args.ctx_size,
        ubatch_size=args.ubatch_size,
        n_gpu_layers=args.n_gpu_layers,
    ) as srv:
        alpha0_res = srv.completion(parity_prompt, n_predict=args.n_predict, n_probs=16, temperature=0.0, seed=42)
        alpha0_log = srv.read_full_log()

    alpha0_vs_unpatched_probs = _compare_top_logprobs(
        unpatched_res.get("completion_probabilities", []),
        alpha0_res.get("completion_probabilities", []),
    )
    report["zero_init_alpha0_identity_test"] = {
        "override_kv_key": override_kv_arg,
        "active_loops_2_logged": "active_loops = 2" in alpha0_log,
        "alpha_override_0_logged": "alpha = 0.000000" in alpha0_log,
        "exact_text_match_with_1pass": alpha0_res["content"] == unpatched_res["content"],
        "first_step_logprobs_vs_1pass": alpha0_vs_unpatched_probs,
        "timings": alpha0_res.get("timings", {}),
    }

    # ------------------------------------------------------------------
    # 4. Live 2-Pass Looped Core
    # ------------------------------------------------------------------
    print(f"[4/5] Running Live 2-pass Looped Core suite ({arch}, alpha={vme_alpha})...", flush=True)
    loop2_prompt_results: list[dict[str, Any]] = []
    pp_speeds_1p: list[float] = []
    tg_speeds_1p: list[float] = []
    pp_speeds_2p: list[float] = []
    tg_speeds_2p: list[float] = []
    chat_check: dict[str, Any] = {"skipped": True, "cjk_char_count": 0, "repetition_check": {"collapsed": False}}

    with ManagedLlamaServer(
        server_bin,
        args.looped_gguf,
        arch=arch,
        extra_args=["--vme-loops", "2"],
        ctx_size=args.ctx_size,
        ubatch_size=args.ubatch_size,
        n_gpu_layers=args.n_gpu_layers,
    ) as srv:
        loop2_cli_log = srv.read_full_log()
        for item in VIETNAMESE_TEST_PROMPTS:
            prompt_s = _format_turn_prompt(item["user"], arch)
            res_2p = srv.completion(prompt_s, n_predict=args.n_predict, n_probs=16, temperature=0.0, seed=42)
            res_1p = unpatched_all[item["id"]]
            lp_diff = _compare_top_logprobs(
                res_1p.get("completion_probabilities", []),
                res_2p.get("completion_probabilities", []),
            )
            rep = _detect_repetition_collapse(res_2p["content"])
            cjk_cnt = _count_cjk(res_2p["content"])

            t1 = res_1p.get("timings", {})
            t2 = res_2p.get("timings", {})
            if t1.get("prompt_per_second"):
                pp_speeds_1p.append(float(t1["prompt_per_second"]))
            if t1.get("predicted_per_second"):
                tg_speeds_1p.append(float(t1["predicted_per_second"]))
            if t2.get("prompt_per_second"):
                pp_speeds_2p.append(float(t2["prompt_per_second"]))
            if t2.get("predicted_per_second"):
                tg_speeds_2p.append(float(t2["predicted_per_second"]))

            loop2_prompt_results.append(
                {
                    "id": item["id"],
                    "subject": item["subject"],
                    "prompt_tokens": int(t2.get("prompt_n", 0)),
                    "predicted_tokens_1pass": int(t1.get("predicted_n", 0)),
                    "predicted_tokens_2pass": int(t2.get("predicted_n", 0)),
                    "pp_tok_s_1pass": round(float(t1.get("prompt_per_second", 0.0)), 2),
                    "tg_tok_s_1pass": round(float(t1.get("predicted_per_second", 0.0)), 2),
                    "pp_tok_s_2pass": round(float(t2.get("prompt_per_second", 0.0)), 2),
                    "tg_tok_s_2pass": round(float(t2.get("predicted_per_second", 0.0)), 2),
                    "pass1_vs_pass2_first_step_logprobs": lp_diff,
                    "text_differs_from_1pass": res_1p["content"] != res_2p["content"],
                    "cjk_char_count": cjk_cnt,
                    "repetition_check": rep,
                    "output_1pass_preview": res_1p["content"][:320],
                    "output_2pass_preview": res_2p["content"][:320],
                }
            )

        if not args.skip_chat_check and looped_meta.get("chat_template_present"):
            chat_res = srv.chat_completion(VIETNAMESE_TEST_PROMPTS[0]["user"], max_tokens=128, temperature=0.0, seed=42)
            chat_text = chat_res["choices"][0]["message"]["content"]
            chat_check = {
                "skipped": False,
                "http_ok": True,
                "finish_reason": chat_res["choices"][0].get("finish_reason"),
                "cjk_char_count": _count_cjk(chat_text),
                "repetition_check": _detect_repetition_collapse(chat_text),
                "output_preview": chat_text[:320],
            }

    # Verify LLAMA_VME_LOOPS=2 env var matches --vme-loops 2 identically
    with ManagedLlamaServer(
        server_bin,
        args.looped_gguf,
        arch=arch,
        env_overrides={"LLAMA_VME_LOOPS": "2"},
        ctx_size=args.ctx_size,
        ubatch_size=args.ubatch_size,
        n_gpu_layers=args.n_gpu_layers,
    ) as srv:
        loop2_env_res = srv.completion(parity_prompt, n_predict=args.n_predict, n_probs=16, temperature=0.0, seed=42)
        loop2_env_log = srv.read_full_log()

    loop2_cli_first_text = loop2_prompt_results[0]["output_2pass_preview"]
    loop2_env_matches_cli = loop2_env_res["content"].startswith(loop2_cli_first_text)

    # ------------------------------------------------------------------
    # 5. Real llama-perplexity check (1-pass vs 2-pass) on Vietnamese text
    # ------------------------------------------------------------------
    if args.skip_perplexity:
        ppl_1p: dict[str, Any] = {"skipped": True, "exit_code": 0, "vme_loops": 1, "ppl": None, "ppl_stderr": None}
        ppl_2p: dict[str, Any] = {"skipped": True, "exit_code": 0, "vme_loops": 2, "ppl": None, "ppl_stderr": None}
    else:
        print(f"[5/5] Running llama-perplexity 1-pass vs 2-pass ({arch})...", flush=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".txt", delete=False) as tf:
            tf.write(VIETNAMESE_PPL_CORPUS)
            corpus_path = Path(tf.name)
        try:
            ppl_1p = _run_perplexity(
                ppl_bin,
                args.looped_gguf,
                corpus_path,
                vme_loops=1,
                ctx_size=512,
                chunks=2,
                n_gpu_layers=args.n_gpu_layers,
            )
            ppl_2p = _run_perplexity(
                ppl_bin,
                args.looped_gguf,
                corpus_path,
                vme_loops=2,
                ctx_size=512,
                chunks=2,
                n_gpu_layers=args.n_gpu_layers,
            )
        finally:
            corpus_path.unlink(missing_ok=True)

    mean_pp_1p = sum(pp_speeds_1p) / len(pp_speeds_1p) if pp_speeds_1p else 0.0
    mean_tg_1p = sum(tg_speeds_1p) / len(tg_speeds_1p) if tg_speeds_1p else 0.0
    mean_pp_2p = sum(pp_speeds_2p) / len(pp_speeds_2p) if pp_speeds_2p else 0.0
    mean_tg_2p = sum(tg_speeds_2p) / len(tg_speeds_2p) if tg_speeds_2p else 0.0

    all_cjk = sum(r["cjk_char_count"] for r in loop2_prompt_results) + int(chat_check.get("cjk_char_count", 0))
    any_collapse = any(r["repetition_check"]["collapsed"] for r in loop2_prompt_results) or bool(
        chat_check.get("repetition_check", {}).get("collapsed", False)
    )
    lp_shifts = [
        r["pass1_vs_pass2_first_step_logprobs"]["max_abs_logprob_diff"]
        for r in loop2_prompt_results
        if r["pass1_vs_pass2_first_step_logprobs"].get("max_abs_logprob_diff") is not None
    ]

    report["two_pass_live_metal_verification"] = {
        "cli_active_loops_2_logged": "active_loops = 2" in loop2_cli_log,
        "env_var_active_loops_2_logged": "active_loops = 2" in loop2_env_log,
        "env_var_matches_cli_flag": loop2_env_matches_cli,
        "is_zero_init_checkpoint": is_zero_init_ckpt,
        "prompts": loop2_prompt_results,
        "openai_chat_completions_check": chat_check,
        "aggregate_metrics": {
            "physical_layers": n_phys,
            "core_layers": n_core,
            "effective_layers_2pass": effective_layers_2pass,
            "theoretical_layer_ratio": theoretical_layer_ratio,
            "mean_pp_tok_s_1pass": round(mean_pp_1p, 2),
            "mean_tg_tok_s_1pass": round(mean_tg_1p, 2),
            "mean_pp_tok_s_2pass": round(mean_pp_2p, 2),
            "mean_tg_tok_s_2pass": round(mean_tg_2p, 2),
            "tg_latency_ratio_2pass_over_1pass": round(mean_tg_1p / mean_tg_2p, 3) if mean_tg_2p > 0 else None,
            "total_cjk_chars_2pass": int(all_cjk),
            "any_repetition_collapse_2pass": bool(any_collapse),
            "min_pass1_vs_pass2_max_logprob_shift": round(min(lp_shifts), 6) if lp_shifts else None,
            "max_pass1_vs_pass2_max_logprob_shift": round(max(lp_shifts), 6) if lp_shifts else None,
        },
    }

    report["perplexity_vietnamese_metal"] = {
        "pass_1": ppl_1p,
        "pass_2": ppl_2p,
        "abs_ppl_diff": round(abs(ppl_2p["ppl"] - ppl_1p["ppl"]), 4)
        if (ppl_1p.get("ppl") is not None and ppl_2p.get("ppl") is not None)
        else None,
    }

    # Overall verdict gate
    one_pass_lp_diff = one_pass_vs_unpatched_probs.get("max_abs_logprob_diff")
    alpha0_lp_diff = alpha0_vs_unpatched_probs.get("max_abs_logprob_diff")
    one_pass_ok = (
        report["one_pass_backward_compatibility"]["cli_flag_active_loops_1_logged"]
        and report["one_pass_backward_compatibility"]["env_var_active_loops_1_logged"]
        and report["one_pass_backward_compatibility"]["unpatched_vs_loop1_cli_exact_text_match"]
        and report["one_pass_backward_compatibility"]["unpatched_vs_loop1_env_exact_text_match"]
        and one_pass_lp_diff is not None
        and one_pass_lp_diff <= 1e-5
    )
    alpha0_ok = (
        report["zero_init_alpha0_identity_test"]["active_loops_2_logged"]
        and report["zero_init_alpha0_identity_test"]["alpha_override_0_logged"]
        and report["zero_init_alpha0_identity_test"]["exact_text_match_with_1pass"]
        and alpha0_lp_diff is not None
        and alpha0_lp_diff <= 1e-4
    )
    lp_shift_ok = bool(lp_shifts) and (max(lp_shifts) <= 1e-4 if is_zero_init_ckpt else min(lp_shifts) > 1e-4)
    ppl_ok = (
        True
        if args.skip_perplexity
        else (
            ppl_1p["exit_code"] == 0
            and ppl_2p["exit_code"] == 0
            and ppl_2p["ppl"] is not None
            and math.isfinite(ppl_2p["ppl"])
        )
    )
    two_pass_ok = (
        report["two_pass_live_metal_verification"]["cli_active_loops_2_logged"]
        and report["two_pass_live_metal_verification"]["env_var_active_loops_2_logged"]
        and loop2_env_matches_cli
        and all_cjk == 0
        and not any_collapse
        and lp_shift_ok
        and ppl_ok
    )
    report["verdict"] = {
        "one_pass_exact_parity": one_pass_ok,
        "zero_init_alpha0_identity": alpha0_ok,
        "two_pass_metal_clean_and_active": two_pass_ok,
        "all_checks_passed": bool(one_pass_ok and alpha0_ok and two_pass_ok),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["verdict"], indent=2))
    print(json.dumps(report["two_pass_live_metal_verification"]["aggregate_metrics"], indent=2))
    print(json.dumps(report["perplexity_vietnamese_metal"], indent=2))
    print(f"Saved report -> {args.output_json}")
    return 0 if report["verdict"]["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
