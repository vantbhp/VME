"""100% Local Offline H100 Batch Runner for Teacher 3 (`openai/gpt-oss-120b`, Method A).

Designed strictly for local execution inside JupyterLab on 1x NVIDIA H100 NVL 94GB
(`DLI+S-FX-24+V1`). Contains ZERO outbound networking, ZERO reverse proxies, and ZERO
tunnel dependencies.

Workflow (Method A):
  1. Run `generate` locally inside H100 JupyterLab to produce `teacher3_outputs.jsonl`.
  2. Download `teacher3_outputs.jsonl` and pass `--teacher3-offline-cache teacher3_outputs.jsonl`
     to `data_factory.council_3_teachers` for exact 2/3 Majority Vote with live TEACHER_1 & TEACHER_2.
  3. Optionally run `verify-compression` locally inside H100 JupyterLab to benchmark
     BF16 / FP8 / 4-bit memory footprint & perplexity.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

try:
    from data_factory.council_3_teachers import build_system_prompt
    from data_factory.sovereignty_guardrail import is_grounded_social_subject
except ImportError:  # pragma: no cover - standalone JupyterLab fallback
    _SOCIAL_SUBJECTS = {
        "lich_su",
        "lịch sử",
        "history",
        "dia_ly",
        "địa lý",
        "địa lí",
        "geography",
        "gdcd",
        "ktpl",
        "giáo dục công dân",
        "kinh tế và pháp luật",
    }

    def is_grounded_social_subject(subject: str | None) -> bool:
        if not subject:
            return False
        norm = subject.strip().lower().replace("-", "_").replace(" ", "_")
        return norm in _SOCIAL_SUBJECTS or subject.strip().lower() in _SOCIAL_SUBJECTS

    def build_system_prompt(
        subject: str,
        *,
        mode: str = "think",
        require_json_rubric: bool = False,
        rag_context: str = "",
    ) -> str:
        rules = [
            "Bạn là giáo viên chuẩn GDPT 2018 Việt Nam. Trả lời bằng tiếng Việt thuần khiết, tuyệt đối không lẫn ký tự chữ Hán."
        ]
        if mode == "think":
            rules.append(
                "Trình bày suy luận súc tích trong cặp thẻ <think>...</think>, sau đó đưa ra lời giải sư phạm rõ ràng."
            )
        else:
            rules.append("Trả lời trực tiếp, ngắn gọn, chính xác, không dùng thẻ <think>.")
        if require_json_rubric:
            rules.append(
                'Cuối câu trả lời bắt buộc có khối ```json {"final_answer": "...", "steps": [...], '
                '"rubric_score_max": 1.0, "pedagogical_hint": "..."} ```.'
            )
        if is_grounded_social_subject(subject) and rag_context:
            rules.append(f"\nNGUỒN SGK ĐƯỢC CUNG CẤP:\n{rag_context}")
        return "\n".join(rules)


DEFAULT_TEACHER3_MODEL = "openai/gpt-oss-120b"
DEFAULT_TEACHER3_NAME = "gpt-oss-120b"
DEFAULT_TEACHER3_SLOT = "TEACHER_3"

_DEFAULT_COMPRESSION_EVAL_TEXTS = [
    "Giải phương trình bậc hai x^2 - 5x + 6 = 0 theo chương trình GDPT 2018.",
    "Tính đạo hàm của hàm số f(x) = x^3 - 3x^2 + 2x - 1 tại điểm x = 2.",
    "Một vật khối lượng 2 kg chuyển động thẳng đều với vận tốc 4 m/s. Tính động năng của vật.",
    "Cân bằng phương trình hóa học đốt cháy hoàn toàn khí metan CH4 trong khí oxi O2.",
]


@dataclass
class OfflineGenerateConfig:
    prompts_path: Path
    output_path: Path
    model: str = DEFAULT_TEACHER3_MODEL
    teacher_name: str = DEFAULT_TEACHER3_NAME
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 4096
    quantization: str | None = None
    temperature: float = 0.2
    max_tokens: int = 1536
    batch_size: int = 32
    dry_run_mock: bool = False


def load_processed_ids(output_path: Path) -> set[str]:
    """Read already-completed sample IDs from an existing `teacher3_outputs.jsonl`."""
    done: set[str] = set()
    if not output_path.exists():
        return done
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            if "id" in rec:
                done.add(str(rec["id"]))
    return done


def load_pending_prompts(prompts_path: Path, done_ids: set[str]) -> tuple[list[dict[str, Any]], int, int]:
    """Load prompts from JSONL, skipping already processed IDs and ungrounded social items."""
    pending: list[dict[str, Any]] = []
    skipped_existing = 0
    skipped_ungrounded_social = 0

    with prompts_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            sample_id = str(item.get("id", f"sample-{idx}"))
            item["id"] = sample_id

            if sample_id in done_ids:
                skipped_existing += 1
                continue

            subject = str(item.get("subject", "toan"))
            rag_context = str(item.get("rag_context", "")).strip()
            if is_grounded_social_subject(subject) and not rag_context:
                # Hard rule: never generate History/Geography/GDCD from Teacher parametric memory
                skipped_ungrounded_social += 1
                continue

            pending.append(item)

    return pending, skipped_existing, skipped_ungrounded_social


def _build_chat_messages(sample: dict[str, Any]) -> list[dict[str, Any]]:
    subject = str(sample.get("subject", "toan"))
    mode = str(sample.get("mode", "think"))
    require_json = bool(sample.get("require_json_rubric", False))
    rag_context = str(sample.get("rag_context", "")).strip()
    sys_prompt = build_system_prompt(
        subject,
        mode=mode,
        require_json_rubric=require_json,
        rag_context=rag_context,
    )
    prompt_text = str(sample["prompt"])
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": prompt_text},
    ]


def _mock_teacher3_response(sample: dict[str, Any]) -> str:
    """Deterministic Vietnamese pedagogical response used ONLY in `--dry-run-mock` tests."""
    expected_ans = str(sample.get("mock_answer", sample.get("ground_truth", "1"))).strip() or "1"
    prompt = str(sample.get("prompt", ""))
    mode = str(sample.get("mode", "think"))
    require_json = bool(sample.get("require_json_rubric", False))

    parts: list[str] = []
    if mode == "think":
        parts.append(
            f"<think>Phân tích yêu cầu bài toán: {prompt[:80]}. "
            f"Kiểm tra điều kiện và biến đổi đại số để thu được kết quả {expected_ans}.</think>"
        )
    parts.append(f"Lời giải chi tiết theo chương trình GDPT 2018:\nĐáp án: {expected_ans}")
    if require_json:
        rubric_payload = json.dumps(
            {
                "final_answer": expected_ans,
                "steps": ["Phân tích đề bài", "Áp dụng công thức chuẩn", "Kết luận đáp án"],
                "rubric_score_max": 1.0,
                "pedagogical_hint": "Kiểm tra lại điều kiện xác định trước khi kết luận.",
            },
            ensure_ascii=False,
        )
        parts.append(f"```json\n{rubric_payload}\n```")
    return "\n".join(parts)


def _extract_vllm_text(request_output: Any) -> str:
    outputs = getattr(request_output, "outputs", None)
    if outputs:
        text = str(getattr(outputs[0], "text", "")).strip()
        if "assistantfinal" in text:
            return text.split("assistantfinal", 1)[1].strip()
        return text
    return ""


def run_offline_generate(cfg: OfflineGenerateConfig) -> dict[str, Any]:
    """Execute resumable local offline Teacher-3 generation on H100 (or `--dry-run-mock`)."""
    done_ids = load_processed_ids(cfg.output_path)
    pending, skipped_existing, skipped_ungrounded = load_pending_prompts(cfg.prompts_path, done_ids)

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cfg.output_path.exists():
        cfg.output_path.touch()

    written_count = 0
    t0 = time.perf_counter()

    if not pending:
        return {
            "mode": "dry_run_mock" if cfg.dry_run_mock else "vllm_local",
            "model": cfg.model,
            "processed_new": 0,
            "skipped_existing": skipped_existing,
            "skipped_ungrounded_social": skipped_ungrounded,
            "output_path": str(cfg.output_path),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    llm = None
    sampling_params = None
    if not cfg.dry_run_mock:
        from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

        llm_kwargs: dict[str, Any] = {
            "model": cfg.model,
            "tensor_parallel_size": cfg.tensor_parallel_size,
            "gpu_memory_utilization": cfg.gpu_memory_utilization,
            "max_model_len": cfg.max_model_len,
            "trust_remote_code": True,
        }
        if cfg.quantization and cfg.quantization.lower() != "none":
            llm_kwargs["quantization"] = cfg.quantization

        llm = LLM(**llm_kwargs)
        sampling_params = SamplingParams(
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )

    batch_size = max(1, cfg.batch_size)
    with cfg.output_path.open("a", encoding="utf-8") as out_fh:
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            if cfg.dry_run_mock:
                raw_texts = [_mock_teacher3_response(item) for item in batch]
            else:
                assert llm is not None and sampling_params is not None
                messages_batch = [_build_chat_messages(item) for item in batch]
                if hasattr(llm, "chat"):
                    outputs = llm.chat(messages_batch, sampling_params=sampling_params)
                else:  # pragma: no cover - older vLLM fallback
                    prompts_txt = [
                        "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:"
                        for msgs in messages_batch
                    ]
                    outputs = llm.generate(prompts_txt, sampling_params=sampling_params)
                raw_texts = [_extract_vllm_text(out) for out in outputs]

            for item, raw_text in zip(batch, raw_texts):
                record = {
                    "id": str(item["id"]),
                    "teacher_slot": DEFAULT_TEACHER3_SLOT,
                    "teacher_name": cfg.teacher_name,
                    "raw_text": raw_text,
                    "model": cfg.model,
                }
                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                written_count += 1
            out_fh.flush()

    return {
        "mode": "dry_run_mock" if cfg.dry_run_mock else "vllm_local",
        "model": cfg.model,
        "processed_new": written_count,
        "skipped_existing": skipped_existing,
        "skipped_ungrounded_social": skipped_ungrounded,
        "output_path": str(cfg.output_path),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


@dataclass
class CompressionBenchmarkEntry:
    precision: str
    bits_per_weight: int
    model_memory_gb: float
    compression_ratio_vs_bf16: float
    eval_perplexity: float
    tokens_evaluated: int
    tokens_per_sec: float


def _load_eval_texts(eval_texts_jsonl: Path | None, max_samples: int) -> list[str]:
    if eval_texts_jsonl is None:
        return _DEFAULT_COMPRESSION_EVAL_TEXTS[:max_samples]
    texts: list[str] = []
    with eval_texts_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            txt = str(obj.get("text") or obj.get("prompt") or obj.get("response") or "").strip()
            if txt:
                texts.append(txt)
            if len(texts) >= max_samples:
                break
    return texts or _DEFAULT_COMPRESSION_EVAL_TEXTS[:max_samples]


def _quantize_linear_weights_simulated(model: torch.nn.Module, bits: int) -> None:
    """Apply symmetric per-row weight-only fake quantization (8-bit or 4-bit) for dry-run check."""
    if bits >= 16:
        return
    qmax = float((1 << (bits - 1)) - 1)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                w = module.weight.data
                scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
                w_q = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
                module.weight.data.copy_(w_q)


def _precision_bits(precision: str) -> int:
    norm = precision.strip().lower()
    if norm in ("bf16", "bfloat16", "fp16", "float16"):
        return 16
    if norm in ("fp8", "int8", "w8a8"):
        return 8
    if norm in ("int4", "nf4", "4bit", "awq", "gptq"):
        return 4
    raise ValueError(f"Unsupported compression precision '{precision}'. Expected bf16, fp8, or int4.")


def run_verify_compression(
    *,
    model_id: str = DEFAULT_TEACHER3_MODEL,
    precisions: list[str] | None = None,
    eval_texts_jsonl: Path | None = None,
    max_eval_samples: int = 4,
    dry_run_mock: bool = False,
) -> dict[str, Any]:
    """Benchmark BF16 / FP8 / 4-bit memory footprint & perplexity locally on H100 (or mock CPU)."""
    selected = precisions or ["bf16", "fp8", "int4"]
    texts = _load_eval_texts(eval_texts_jsonl, max_eval_samples)
    entries: list[CompressionBenchmarkEntry] = []

    if dry_run_mock:
        from architecture.modeling_gemma4_loop import (
            SyntheticGemma4Config,
            SyntheticGemma4ForConditionalGeneration,
        )

        torch.manual_seed(42)
        syn_cfg = SyntheticGemma4Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_kv_shared_layers=1,
        )
        base_proto = SyntheticGemma4ForConditionalGeneration(syn_cfg)
        base_state = {k: v.clone() for k, v in base_proto.state_dict().items()}
        param_count = sum(p.numel() for p in base_proto.parameters())

        # Deterministic byte-level encoding mapped into vocab_size for real cross-entropy perplexity
        batches = [
            torch.tensor([[max(1, b % (syn_cfg.vocab_size - 1)) for b in t.encode("utf-8")[:48]]], dtype=torch.long)
            for t in texts
        ]

        for prec in selected:
            bits = _precision_bits(prec)
            m = SyntheticGemma4ForConditionalGeneration(syn_cfg)
            m.load_state_dict(base_state)
            _quantize_linear_weights_simulated(m, bits=bits)
            m.eval()

            total_nll = 0.0
            total_toks = 0
            t0 = time.perf_counter()
            with torch.no_grad():
                for ids in batches:
                    if ids.shape[1] < 2:
                        continue
                    out = m(input_ids=ids, labels=ids, use_cache=False)
                    n_pred = int(ids.shape[1] - 1)
                    total_nll += float(out.loss.item()) * n_pred
                    total_toks += n_pred
            dt = max(time.perf_counter() - t0, 1e-6)
            ppl = math.exp(min(total_nll / max(total_toks, 1), 20.0))
            mem_gb = round((param_count * (bits / 8.0)) / (1024**3), 6)
            entries.append(
                CompressionBenchmarkEntry(
                    precision=prec,
                    bits_per_weight=bits,
                    model_memory_gb=mem_gb,
                    compression_ratio_vs_bf16=round(16.0 / bits, 2),
                    eval_perplexity=round(ppl, 4),
                    tokens_evaluated=total_toks,
                    tokens_per_sec=round(total_toks / dt, 2),
                )
            )
        return {
            "mode": "dry_run_mock",
            "model": model_id,
            "num_eval_texts": len(texts),
            "benchmarks": [asdict(e) for e in entries],
        }

    # Real local H100 execution via Transformers / BitsAndBytes / FP8
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for prec in selected:
        bits = _precision_bits(prec)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        load_kwargs: dict[str, Any] = {"device_map": "auto", "trust_remote_code": True}
        if bits == 16:
            load_kwargs["torch_dtype"] = torch.bfloat16
        elif bits == 8:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        model.eval()

        total_nll = 0.0
        total_toks = 0
        t0 = time.perf_counter()
        with torch.no_grad():
            for txt in texts:
                enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=1024).to(device)
                ids = enc["input_ids"]
                if ids.shape[1] < 2:
                    continue
                out = model(input_ids=ids, labels=ids)
                n_pred = int(ids.shape[1] - 1)
                total_nll += float(out.loss.item()) * n_pred
                total_toks += n_pred
        dt = max(time.perf_counter() - t0, 1e-6)

        if torch.cuda.is_available():
            mem_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        else:
            mem_gb = round(sum(p.numel() * (bits / 8.0) for p in model.parameters()) / (1024**3), 4)

        ppl = math.exp(min(total_nll / max(total_toks, 1), 20.0))
        entries.append(
            CompressionBenchmarkEntry(
                precision=prec,
                bits_per_weight=bits,
                model_memory_gb=mem_gb,
                compression_ratio_vs_bf16=round(16.0 / bits, 2),
                eval_perplexity=round(ppl, 4),
                tokens_evaluated=total_toks,
                tokens_per_sec=round(total_toks / dt, 2),
            )
        )
        del model

    return {
        "mode": "local_h100",
        "model": model_id,
        "num_eval_texts": len(texts),
        "benchmarks": [asdict(e) for e in entries],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="100% Local Offline H100 Runner for Teacher 3 (`openai/gpt-oss-120b`, Method A)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen_p = sub.add_parser("generate", help="Run local vLLM batch inference and save teacher3_outputs.jsonl.")
    gen_p.add_argument("--prompts", required=True, help="Input prompts JSONL.")
    gen_p.add_argument("--output", required=True, help="Output teacher3_outputs.jsonl path.")
    gen_p.add_argument("--model", default=DEFAULT_TEACHER3_MODEL)
    gen_p.add_argument("--teacher-name", default=DEFAULT_TEACHER3_NAME)
    gen_p.add_argument("--tensor-parallel-size", type=int, default=1)
    gen_p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    gen_p.add_argument("--max-model-len", type=int, default=4096)
    gen_p.add_argument("--quantization", default="none", help="auto-detect from model config (none), or fp8/awq/mxfp4")
    gen_p.add_argument("--temperature", type=float, default=0.2)
    gen_p.add_argument("--max-tokens", type=int, default=1536)
    gen_p.add_argument("--batch-size", type=int, default=32)
    gen_p.add_argument("--dry-run-mock", action="store_true", help="Run deterministic mock without vLLM/GPU.")

    cmp_p = sub.add_parser("verify-compression", help="Benchmark BF16/FP8/4-bit memory & perplexity locally.")
    cmp_p.add_argument("--model", default=DEFAULT_TEACHER3_MODEL)
    cmp_p.add_argument("--precisions", default="bf16,fp8,int4")
    cmp_p.add_argument("--eval-texts-jsonl", default="")
    cmp_p.add_argument("--max-eval-samples", type=int, default=4)
    cmp_p.add_argument("--dry-run-mock", action="store_true")
    cmp_p.add_argument("--report-out", default="")

    args = parser.parse_args()

    if args.command == "generate":
        summary = run_offline_generate(
            OfflineGenerateConfig(
                prompts_path=Path(args.prompts),
                output_path=Path(args.output),
                model=args.model,
                teacher_name=args.teacher_name,
                tensor_parallel_size=args.tensor_parallel_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                quantization=args.quantization,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                batch_size=args.batch_size,
                dry_run_mock=args.dry_run_mock,
            )
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "verify-compression":
        prec_list = [p.strip() for p in args.precisions.split(",") if p.strip()]
        eval_path = Path(args.eval_texts_jsonl) if args.eval_texts_jsonl else None
        report = run_verify_compression(
            model_id=args.model,
            precisions=prec_list,
            eval_texts_jsonl=eval_path,
            max_eval_samples=args.max_eval_samples,
            dry_run_mock=args.dry_run_mock,
        )
        payload = json.dumps(report, indent=2, ensure_ascii=False)
        print(payload)
        if args.report_out:
            out_p = Path(args.report_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(payload, encoding="utf-8")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
