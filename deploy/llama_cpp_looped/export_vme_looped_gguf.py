#!/usr/bin/env python3
"""Export / inject VME Looped Core metadata & transition norm into Gemma-4 or Mistral-3 GGUF.

Supports both VME architectures natively in the unified `llama.cpp` Looped Core build:
  - `gemma4`   (VME-1.0 / VME-1.1 12-24-12 Prelude-Core-Coda, 48 physical -> 72 effective layers)
  - `mistral3` (VME-LTF-Large-1.0 10-20-10 Prelude-Core-Coda, 40 physical -> 60 effective layers)

Supports two workflows:
  1. Fast lossless injection into an existing Gemma-4 or Mistral-3 GGUF (Q4_K_M, Mixed-16GB, Q8_0, BF16, F16)
     streaming all quantized tensors byte-for-byte in O(1) RAM:
       python export_vme_looped_gguf.py \
           --input-gguf model-Q4_K_M.gguf \
           --vme-modules /path/to/vme_loop_modules.safetensors \
           --output-gguf model-Q4_K_M-Looped.gguf \
           --arch auto

  2. End-to-end HF -> GGUF conversion via `llama.cpp/convert_hf_to_gguf.py`, followed by
     VME looped metadata + `vme.loop_norm.weight` injection:
       python export_vme_looped_gguf.py \
           --from-hf /path/to/hf-checkpoint \
           --llama-cpp-dir /path/to/llama.cpp \
           --outtype bf16 \
           --output-gguf model-bf16-Looped.gguf \
           --arch auto

Injected GGUF keys (100% backward compatible when absent):
  - `{arch}.vme.loop_start`  (uint32; default 12 for gemma4, 10 for mistral3)
  - `{arch}.vme.loop_end`    (uint32; default 36 for gemma4, 30 for mistral3)
  - `{arch}.vme.loop_alpha`  (float32, trained scalar gate alpha)
  - `tokenizer.chat_template` (optional UTF-8 Jinja2 template string)

Injected GGUF tensor:
  - `vme.loop_norm.weight`   (1D F32 `[n_embd]`, exact `VMERMSNorm` weight, no +1 offset)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SUPPORTED_ARCHES: tuple[str, ...] = ("gemma4", "mistral3")

DEFAULT_LOOP_BOUNDS_BY_ARCH: dict[str, tuple[int, int]] = {
    "gemma4": (12, 36),   # 12-24-12 Prelude-Core-Coda (48 physical layers)
    "mistral3": (10, 30), # 10-20-10 Prelude-Core-Coda (40 physical layers)
}


def _import_gguf(llama_cpp_dir: Path | None) -> Any:
    candidates: list[Path] = []
    if llama_cpp_dir is not None:
        candidates.append(llama_cpp_dir / "gguf-py")
    candidates.append(Path("/Volumes/AISoloFounder_1TB/vme_gguf_work/llama.cpp/gguf-py"))
    for cand in candidates:
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    try:
        import gguf  # type: ignore[import-not-found]

        return gguf
    except ImportError as exc:
        raise ImportError(
            "Unable to import `gguf`. Install `gguf` or pass `--llama-cpp-dir /path/to/llama.cpp`."
        ) from exc


def load_vme_loop_modules(
    modules_path: Path,
    *,
    loop_config_path: Path | None = None,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """Load `(loop_alpha, loop_norm_weight_f32, loop_meta)` from `.safetensors` or `.pt`."""
    if not modules_path.is_file():
        raise FileNotFoundError(f"VME loop modules file not found: {modules_path}")

    loop_meta: dict[str, Any] = {}
    if loop_config_path is None:
        for cfg_name in ("vme_loop_config.json", "vme_looped_dense_config.json"):
            sibling_cfg = modules_path.parent / cfg_name
            if sibling_cfg.is_file():
                loop_config_path = sibling_cfg
                break
    if loop_config_path is not None and loop_config_path.is_file():
        loop_meta = json.loads(loop_config_path.read_text(encoding="utf-8"))

    suffix = modules_path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors.torch import load_file as safetensors_load_file

        state = safetensors_load_file(str(modules_path), device="cpu")
        alpha_t = state.get("loop_alpha")
        norm_t = state.get("loop_transition_norm.weight")
        if norm_t is None:
            norm_t = state.get("vme.loop_norm.weight")
        if alpha_t is None or norm_t is None:
            raise KeyError(
                f"Expected `loop_alpha` and `loop_transition_norm.weight` in {modules_path}; "
                f"found keys: {sorted(state.keys())}"
            )
        loop_alpha = float(alpha_t.float().reshape(-1)[0].item())
        norm_w = norm_t.detach().cpu().float().contiguous().numpy().astype(np.float32, copy=False)
        return loop_alpha, norm_w, loop_meta

    import torch

    payload = torch.load(str(modules_path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"Unexpected payload type in {modules_path}: {type(payload).__name__}")

    if "state_dict" in payload and isinstance(payload["state_dict"], dict) and "loop_alpha" not in payload:
        payload = payload["state_dict"]

    alpha_t = payload.get("loop_alpha")
    if alpha_t is None:
        raise KeyError(f"Missing `loop_alpha` in {modules_path}; found keys: {sorted(payload.keys())}")
    loop_alpha = float(alpha_t.float().reshape(-1)[0].item())

    if "loop_transition_norm.weight" in payload:
        norm_t = payload["loop_transition_norm.weight"]
    elif "vme.loop_norm.weight" in payload:
        norm_t = payload["vme.loop_norm.weight"]
    elif "loop_transition_norm" in payload and isinstance(payload["loop_transition_norm"], dict):
        norm_t = payload["loop_transition_norm"]["weight"]
    else:
        raise KeyError(
            f"Missing `loop_transition_norm.weight` (or `loop_transition_norm['weight']`) in {modules_path}; "
            f"found keys: {sorted(payload.keys())}"
        )

    norm_w = norm_t.detach().cpu().float().contiguous().numpy().astype(np.float32, copy=False)
    return loop_alpha, norm_w, loop_meta


def resolve_vme11_chat_template() -> str:
    """Import canonical VME-1.1 Gemma-4 Jinja2 chat template from `architecture/prompt_format.py`."""
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from architecture.prompt_format import VME11_GEMMA4_JINJA_TEMPLATE

    return str(VME11_GEMMA4_JINJA_TEMPLATE)


def _stream_copy_bytes(fin: Any, fout: Any, n_bytes: int, chunk_size: int = 16 * 1024 * 1024) -> None:
    remaining = n_bytes
    while remaining > 0:
        to_read = min(chunk_size, remaining)
        buf = fin.read(to_read)
        if len(buf) != to_read:
            raise IOError(f"Short read while streaming GGUF tensor: got {len(buf)} of {to_read} bytes")
        fout.write(buf)
        remaining -= to_read


def inject_vme_loop_into_gguf(
    input_gguf: Path,
    output_gguf: Path,
    *,
    loop_start: int | None = None,
    loop_end: int | None = None,
    loop_alpha: float,
    loop_norm_weight: np.ndarray,
    expected_arch: str = "auto",
    chat_template: str | None = None,
    llama_cpp_dir: Path | None = None,
) -> dict[str, Any]:
    """Copy all KV metadata and quantized tensors byte-for-byte, injecting VME loop keys & norm tensor."""
    t0 = time.perf_counter()
    gguf = _import_gguf(llama_cpp_dir)

    if expected_arch not in ("auto", *SUPPORTED_ARCHES):
        raise ValueError(
            f"Unsupported `--arch` value {expected_arch!r}; expected one of ('auto', {', '.join(repr(a) for a in SUPPORTED_ARCHES)})"
        )
    if not input_gguf.is_file():
        raise FileNotFoundError(f"Input GGUF not found: {input_gguf}")
    if input_gguf.resolve() == output_gguf.resolve():
        raise ValueError("`output_gguf` must be distinct from `input_gguf` to prevent corrupting the source file.")

    reader = gguf.GGUFReader(str(input_gguf), mode="r")

    arch_field = reader.get_field("general.architecture")
    if arch_field is None:
        raise ValueError(f"Input GGUF {input_gguf} is missing `general.architecture`")
    arch = str(arch_field.contents())
    if expected_arch == "auto":
        if arch not in SUPPORTED_ARCHES:
            raise ValueError(
                f"Unsupported GGUF `general.architecture == {arch!r}`; "
                f"supported VME looped architectures: {SUPPORTED_ARCHES}"
            )
    elif arch != expected_arch:
        raise ValueError(f"Expected `general.architecture == {expected_arch!r}`, got {arch!r}")

    default_start, default_end = DEFAULT_LOOP_BOUNDS_BY_ARCH[arch]
    eff_loop_start = default_start if loop_start is None else int(loop_start)
    eff_loop_end = default_end if loop_end is None else int(loop_end)

    block_count = int(reader.get_field(f"{arch}.block_count").contents())
    n_embd = int(reader.get_field(f"{arch}.embedding_length").contents())
    shared_kv_field = reader.get_field(f"{arch}.attention.shared_kv_layers")
    n_shared_kv = int(shared_kv_field.contents()) if shared_kv_field is not None else 0
    n_kv_from_start = block_count - n_shared_kv

    if not (0 <= eff_loop_start < eff_loop_end <= n_kv_from_start):
        raise ValueError(
            f"Invalid VME loop range [{eff_loop_start}, {eff_loop_end}) for arch={arch!r}, "
            f"block_count={block_count}, shared_kv_layers={n_shared_kv} (n_kv_from_start={n_kv_from_start})."
        )

    norm_f32 = np.ascontiguousarray(loop_norm_weight, dtype=np.float32).reshape(-1)
    if norm_f32.shape != (n_embd,):
        raise ValueError(
            f"vme.loop_norm.weight shape mismatch for arch={arch!r}: expected ({n_embd},), got {norm_f32.shape}"
        )

    alignment_field = reader.get_field("general.alignment")
    data_alignment = int(alignment_field.contents()) if alignment_field is not None else gguf.GGUF_DEFAULT_ALIGNMENT

    output_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(output_gguf), arch=arch, endianess=reader.endianess)
    if data_alignment != gguf.GGUF_DEFAULT_ALIGNMENT:
        writer.add_custom_alignment(data_alignment)

    # 1. Preserve all existing KV metadata keys (except internal GGUF.* header counters and overwritten keys)
    vme_override_keys = {
        f"{arch}.vme.loop_start",
        f"{arch}.vme.loop_end",
        f"{arch}.vme.loop_alpha",
    }
    if chat_template is not None:
        vme_override_keys.add("tokenizer.chat_template")

    copied_kv = 0
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key in vme_override_keys:
            continue
        if key == "general.alignment":
            continue
        vtype = field.types[0]
        if vtype == gguf.GGUFValueType.ARRAY:
            sub_type = field.types[1]
            val = field.contents()
            writer.add_key_value(key, val, gguf.GGUFValueType.ARRAY, sub_type=sub_type)
        else:
            val = field.contents()
            writer.add_key_value(key, val, vtype)
        copied_kv += 1

    # 2. Inject VME Looped Core metadata keys
    writer.add_uint32(f"{arch}.vme.loop_start", eff_loop_start)
    writer.add_uint32(f"{arch}.vme.loop_end", eff_loop_end)
    writer.add_float32(f"{arch}.vme.loop_alpha", float(loop_alpha))

    if chat_template is not None:
        writer.add_chat_template(chat_template)

    # 3. Register all existing tensors (skipping any stale vme.loop_norm.weight so re-injection is idempotent)
    kept_tensors = [t for t in reader.tensors if t.name != "vme.loop_norm.weight"]
    for t in kept_tensors:
        # GGUFReader exposes `t.shape` in GGML order [ne0, ne1, ...]; GGUFWriter reverses `ti.shape` on write.
        # Pass a non-uint8 numpy dtype alongside `raw_dtype=t.tensor_type` so GGUFWriter preserves shape verbatim.
        row_major_shape = tuple(int(d) for d in reversed(t.shape))
        writer.add_tensor_info(
            name=t.name,
            tensor_shape=row_major_shape,
            tensor_dtype=np.dtype(np.float32),
            tensor_nbytes=int(t.n_bytes),
            raw_dtype=t.tensor_type,
        )

    # 4. Register new 1D F32 tensor `vme.loop_norm.weight`
    writer.add_tensor_info(
        name="vme.loop_norm.weight",
        tensor_shape=(n_embd,),
        tensor_dtype=np.dtype(np.float32),
        tensor_nbytes=int(norm_f32.nbytes),
        raw_dtype=gguf.GGMLQuantizationType.F32,
    )

    # 5. Write header, KV section, tensor info table, and stream raw tensor payloads in O(1) RAM
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    assert writer.fout is not None and len(writer.fout) == 1
    fout = writer.fout[0]
    writer.write_padding(fout, fout.tell())

    with open(input_gguf, "rb") as fin:
        for t in kept_tensors:
            fin.seek(int(t.data_offset))
            _stream_copy_bytes(fin, fout, int(t.n_bytes))
            writer.write_padding(fout, int(t.n_bytes))

    # Write `vme.loop_norm.weight` payload
    norm_to_write = norm_f32
    if reader.endianess != gguf.GGUFEndian.LITTLE and sys.byteorder == "little":
        norm_to_write = norm_f32.byteswap(inplace=False)
    fout.write(norm_to_write.tobytes())
    writer.write_padding(fout, int(norm_f32.nbytes))

    writer.flush()
    writer.close()

    elapsed_s = time.perf_counter() - t0
    out_bytes = output_gguf.stat().st_size
    return {
        "input_gguf": str(input_gguf),
        "output_gguf": str(output_gguf),
        "arch": arch,
        "block_count": block_count,
        "n_embd": n_embd,
        "n_shared_kv_layers": n_shared_kv,
        "vme_loop_start": eff_loop_start,
        "vme_loop_end": eff_loop_end,
        "vme_loop_alpha": float(loop_alpha),
        "vme_loop_tanh_alpha": float(np.tanh(loop_alpha)),
        "vme_loop_norm_min": float(norm_f32.min()),
        "vme_loop_norm_max": float(norm_f32.max()),
        "vme_loop_norm_mean": float(norm_f32.mean()),
        "chat_template_embedded": chat_template is not None,
        "copied_kv_keys": copied_kv,
        "tensor_count": len(kept_tensors) + 1,
        "output_size_bytes": out_bytes,
        "elapsed_seconds": round(elapsed_s, 3),
    }


def _convert_hf_to_base_gguf(
    hf_dir: Path,
    tmp_gguf: Path,
    *,
    llama_cpp_dir: Path,
    outtype: str,
) -> None:
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found at {converter}")
    cmd = [
        sys.executable,
        str(converter),
        str(hf_dir),
        "--outfile",
        str(tmp_gguf),
        "--outtype",
        outtype,
    ]
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inject VME Looped Core metadata & vme.loop_norm.weight into a Gemma-4 or Mistral-3 GGUF."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--input-gguf", type=Path, help="Existing Gemma-4 or Mistral-3 GGUF to inject into.")
    src_group.add_argument("--from-hf", type=Path, help="HF checkpoint dir to convert first via convert_hf_to_gguf.py.")

    parser.add_argument("--output-gguf", type=Path, required=True, help="Output VME Looped GGUF path.")
    parser.add_argument(
        "--arch",
        type=str,
        choices=("auto", *SUPPORTED_ARCHES),
        default="auto",
        help="Target GGUF architecture (`auto` reads `general.architecture` and validates gemma4|mistral3).",
    )
    parser.add_argument(
        "--vme-modules",
        type=Path,
        default=None,
        help="Path to `vme_loop_modules.safetensors` or `vme_loop_modules.pt` (auto-detected if --from-hf is set).",
    )
    parser.add_argument(
        "--loop-config",
        type=Path,
        default=None,
        help="Optional `vme_loop_config.json` or `vme_looped_dense_config.json` path.",
    )
    parser.add_argument(
        "--loop-start",
        type=int,
        default=None,
        help="Core loop start layer index (default from config, or 12 for gemma4 / 10 for mistral3).",
    )
    parser.add_argument(
        "--loop-end",
        type=int,
        default=None,
        help="Core loop end layer index (default from config, or 36 for gemma4 / 30 for mistral3).",
    )
    parser.add_argument(
        "--alpha-override",
        type=float,
        default=None,
        help="Optional float32 override for `{arch}.vme.loop_alpha` (e.g. 0.0 for Step-0 identity parity testing).",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=Path("/Volumes/AISoloFounder_1TB/vme_gguf_work/llama.cpp"),
        help="Path to llama.cpp checkout containing gguf-py/ and convert_hf_to_gguf.py.",
    )
    parser.add_argument("--outtype", type=str, default="bf16", help="Outtype for --from-hf conversion (default: bf16).")

    tpl_group = parser.add_mutually_exclusive_group()
    tpl_group.add_argument("--chat-template", type=str, default=None, help="Raw Jinja2 string for tokenizer.chat_template.")
    tpl_group.add_argument("--chat-template-file", type=Path, default=None, help="File containing Jinja2 chat template.")
    tpl_group.add_argument(
        "--embed-vme11-chat-template",
        action="store_true",
        help="Embed canonical VME-1.1 Gemma-4 Jinja2 template from architecture/prompt_format.py (gemma4 only).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    modules_path = args.vme_modules
    if modules_path is None and args.from_hf is not None:
        for candidate in ("vme_loop_modules.safetensors", "vme_loop_modules.pt"):
            p = args.from_hf / candidate
            if p.is_file():
                modules_path = p
                break
    if modules_path is None:
        raise ValueError("Please specify `--vme-modules` pointing to `vme_loop_modules.safetensors` or `.pt`.")

    loop_alpha, norm_w, loop_meta = load_vme_loop_modules(modules_path, loop_config_path=args.loop_config)
    if args.alpha_override is not None:
        loop_alpha = float(args.alpha_override)

    cfg_start: int | None = None
    cfg_end: int | None = None
    if "prelude_layers" in loop_meta and "core_layers" in loop_meta:
        cfg_start = int(loop_meta["prelude_layers"])
        cfg_end = cfg_start + int(loop_meta["core_layers"])
    loop_start = args.loop_start if args.loop_start is not None else cfg_start
    loop_end = args.loop_end if args.loop_end is not None else cfg_end

    chat_template: str | None = None
    if args.embed_vme11_chat_template:
        if args.arch == "mistral3":
            raise ValueError(
                "`--embed-vme11-chat-template` is Gemma-4 specific; omit it or pass `--chat-template-file` for mistral3."
            )
        chat_template = resolve_vme11_chat_template()
    elif args.chat_template_file is not None:
        chat_template = args.chat_template_file.read_text(encoding="utf-8")
    elif args.chat_template is not None:
        chat_template = args.chat_template

    if args.from_hf is not None:
        with tempfile.TemporaryDirectory(prefix="vme_gguf_export_") as tmp_dir:
            tmp_gguf = Path(tmp_dir) / "base_converted.gguf"
            _convert_hf_to_base_gguf(
                args.from_hf,
                tmp_gguf,
                llama_cpp_dir=args.llama_cpp_dir,
                outtype=args.outtype,
            )
            summary = inject_vme_loop_into_gguf(
                tmp_gguf,
                args.output_gguf,
                loop_start=loop_start,
                loop_end=loop_end,
                loop_alpha=loop_alpha,
                loop_norm_weight=norm_w,
                expected_arch=args.arch,
                chat_template=chat_template,
                llama_cpp_dir=args.llama_cpp_dir,
            )
    else:
        summary = inject_vme_loop_into_gguf(
            args.input_gguf,
            args.output_gguf,
            loop_start=loop_start,
            loop_end=loop_end,
            loop_alpha=loop_alpha,
            loop_norm_weight=norm_w,
            expected_arch=args.arch,
            chat_template=chat_template,
            llama_cpp_dir=args.llama_cpp_dir,
        )

    if args.embed_vme11_chat_template and summary["arch"] != "gemma4":
        raise ValueError(
            f"`--embed-vme11-chat-template` was used with detected arch={summary['arch']!r}; expected 'gemma4'."
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
