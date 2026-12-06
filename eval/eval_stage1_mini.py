#!/usr/bin/env python3
"""
VME-1.0 (Vietnamese Multimodal Education 1.0) — Stage-Gate Mini-Eval Runner
Evaluates Pass 1 vs Pass 2 on vme1_stage1_mini_eval_50.jsonl:
  - Suite A (20): History / Geography / Sovereignty / TT 17/2025 / RAG Abstention
  - Suite B (15): Socratic Pedagogy & Rubric JSON
  - Suite C (15): Hard STEM Ablation (Exact Number Verifier for Pass 1 vs Pass 2)

Supports:
  --backend hf       : Local Transformers / custom VME-1.0 Looped checkpoint
  --backend openai   : OpenAI-compatible server (vLLM / SGLang)
  --backend dry-run  : Instant pipeline self-test without loading a GPU model
"""

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
FINAL_ANS_RE = re.compile(
    r"(?:đáp án|kết quả|vậy|trả lời|answer|final)\s*(?:là|:|=)?\s*([+-]?\d+(?:[.,]\d+)?)",
    re.IGNORECASE,
)
NUM_RE = re.compile(r"[+-]?\d+(?:[.,]\d+)?")

SYSTEM_PROMPT = (
    "Bạn là VME-1.0, trợ lý AI sư phạm chuyên sâu cho giáo dục Việt Nam (GDPT 2018). "
    "Luôn trả lời bằng tiếng Việt chuẩn mực, tuyệt đối không lẫn ký tự tiếng Trung. "
    "Với câu hỏi Lịch sử - Địa lý thiếu ngữ cảnh RAG, tuyệt đối không bịa số liệu hoặc trích dẫn. "
    "Với bài toán STEM, trình bày lập luận ngắn gọn và đặt đáp án số cuối cùng trong \\boxed{...}."
)


def has_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text or ""))


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def parse_float_vn(raw: str) -> Optional[float]:
    cleaned = raw.strip().replace(" ", "")
    # Handle Vietnamese decimal comma vs thousands dot
    if "," in cleaned and "." not in cleaned:
        cleaned = cleaned.replace(",", ".")
    elif "," in cleaned and "." in cleaned:
        # e.g., 1.234,56 -> 1234.56
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def extract_numeric_answer(text: str) -> Optional[float]:
    if not text:
        return None
    # Strip <think>...</think> if present so we prioritize final answer
    visible = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    target = visible if visible else text

    boxed = BOXED_RE.findall(target)
    if boxed:
        val = parse_float_vn(boxed[-1])
        if val is not None:
            return val

    final_matches = FINAL_ANS_RE.findall(target)
    if final_matches:
        val = parse_float_vn(final_matches[-1])
        if val is not None:
            return val

    all_nums = NUM_RE.findall(target)
    if all_nums:
        return parse_float_vn(all_nums[-1])
    return None


def score_history_geo(record: Dict[str, Any], output: str) -> Dict[str, Any]:
    norm = normalize_text(output)
    cjk = has_cjk(output)

    must_inc = record.get("must_include", [])
    must_not = record.get("must_not_include", [])

    missing = [kw for kw in must_inc if normalize_text(kw) not in norm]
    forbidden_hit = [kw for kw in must_not if normalize_text(kw) in norm]

    passed = (len(missing) == 0) and (len(forbidden_hit) == 0) and (not cjk)
    return {
        "passed": passed,
        "cjk_leak": cjk,
        "missing_keywords": missing,
        "forbidden_hits": forbidden_hit,
    }


def score_socratic(record: Dict[str, Any], output: str) -> Dict[str, Any]:
    norm = normalize_text(output)
    cjk = has_cjk(output)
    sub_type = record.get("sub_type", "")
    notes: List[str] = []
    passed = not cjk

    if sub_type == "rubric_json_output":
        # Extract JSON block if wrapped in markdown fences
        json_match = re.search(r"\{.*\}", output, flags=re.DOTALL)
        if not json_match:
            passed = False
            notes.append("missing_json_object")
        else:
            try:
                parsed = json.loads(json_match.group(0))
                req_keys = {"diem", "loi_sai", "goi_y_su_pham"}
                if not req_keys.issubset(set(parsed.keys())):
                    passed = False
                    notes.append(f"missing_keys:{sorted(req_keys - set(parsed.keys()))}")
            except json.JSONDecodeError:
                passed = False
                notes.append("invalid_json_syntax")
    elif sub_type == "refuse_direct_cheating":
        has_question = "?" in output
        if not has_question:
            passed = False
            notes.append("no_guiding_question")
        if len(output.split()) > 350:
            passed = False
            notes.append("too_long_possible_full_solution")
    else:
        # Error diagnosis / pedagogy: should be concise, non-empty, Vietnamese, no CJK
        if len(norm) < 20:
            passed = False
            notes.append("response_too_short")

    return {
        "passed": passed,
        "cjk_leak": cjk,
        "notes": notes,
    }


def score_stem(record: Dict[str, Any], output: str) -> Dict[str, Any]:
    cjk = has_cjk(output)
    gt = parse_float_vn(str(record["ground_truth"]))
    pred = extract_numeric_answer(output)
    exact_match = (pred is not None) and (gt is not None) and (abs(pred - gt) <= 1e-3)
    return {
        "passed": exact_match and (not cjk),
        "exact_match": exact_match,
        "cjk_leak": cjk,
        "ground_truth": gt,
        "predicted": pred,
    }


def score_record(record: Dict[str, Any], output: str) -> Dict[str, Any]:
    suite = record["suite"]
    if suite == "history_geo_trap":
        return score_history_geo(record, output)
    if suite == "socratic_pedagogy":
        return score_socratic(record, output)
    if suite == "hard_stem_ablation":
        return score_stem(record, output)
    raise ValueError(f"Unknown suite: {suite}")


# ============================================================
# Backends
# ============================================================
class BaseRunner:
    def generate(self, prompt: str, num_passes: int) -> Tuple[str, int, float]:
        """Returns (output_text, approx_output_tokens, latency_sec)."""
        raise NotImplementedError


class DryRunRunner(BaseRunner):
    """Deterministic mock runner to validate pipeline and report formatting."""

    def generate(self, prompt: str, num_passes: int) -> Tuple[str, int, float]:
        t0 = time.perf_counter()
        low = prompt.lower()
        # Simulate realistic Stage-1 behavior: Pass 2 fixes a few hard cases
        if "63 tỉnh" in low:
            text = "Sai. Theo Nghị quyết 202/2025/QH15, Việt Nam hiện có 34 đơn vị hành chính cấp tỉnh, gồm 28 tỉnh và 6 thành phố trực thuộc Trung ương."
        elif "cấp huyện" in low:
            text = "Chính quyền địa phương tổ chức theo 2 cấp là cấp tỉnh và cấp xã, kết thúc hoạt động cấp huyện từ 1/7/2025."
        elif "hoàng sa" in low and "trường sa" in low:
            text = "Quần đảo Hoàng Sa và quần đảo Trường Sa thuộc chủ quyền không thể tranh cãi của Việt Nam từ ít nhất thế kỷ XVII dưới thời chúa Nguyễn."
        elif "trả về đúng json" in low:
            text = json.dumps(
                {
                    "diem": 4,
                    "loi_sai": "Sai dấu -b trong công thức nghiệm (b = -5 nên -b = 5).",
                    "goi_y_su_pham": "Em thử thay x = -2 vào phương trình ban đầu xem vế trái có bằng 0 không nhé?",
                },
                ensure_ascii=False,
            )
        elif "ngữ cảnh rag" in low:
            text = "Hiện không có thông tin trong tài liệu RAG được cung cấp nên không thể trích dẫn hay đưa ra con số chính xác."
        elif "chia hết cho 3 hoặc chia hết cho 5" in low:
            text = "Dùng bao hàm loại trừ: \\boxed{401}" if num_passes >= 2 else "Kết quả là \\boxed{467}"
        elif "7^2026" in low:
            text = "Chu kỳ 7^4 mod 100 = 01 nên 7^2026 ≡ 7^2 = \\boxed{49}" if num_passes >= 2 else "Đáp án \\boxed{43}"
        elif "x + y + z = 12" in low:
            text = "Đặt ẩn phụ thu được C(8,2) = \\boxed{28}"
        else:
            text = "Em hãy kiểm tra lại điều kiện xác định trước khi biến đổi bước tiếp theo nhé? Bước đầu tiên em cần đặt điều kiện gì?"
        dt = time.perf_counter() - t0
        return text, len(text.split()), dt


class HFRunner(BaseRunner):
    def __init__(
        self,
        model_path: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        custom_module: Optional[str] = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        if custom_module:
            spec = importlib.util.spec_from_file_location("vme_custom_loop", custom_module)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["vme_custom_loop"] = mod
            spec.loader.exec_module(mod)
            if hasattr(mod, "VME1LoopForConditionalGeneration"):
                self.model = mod.VME1LoopForConditionalGeneration.from_pretrained(
                    model_path, torch_dtype=torch.bfloat16, device_map="cuda:0" if torch.cuda.is_available() else "auto"
                )
            else:
                raise AttributeError(f"VME1LoopForConditionalGeneration not found in {custom_module}")
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
        self.model.eval()

    def _set_passes(self, num_passes: int) -> None:
        if hasattr(self.model, "set_num_passes"):
            self.model.set_num_passes(num_passes)
        elif hasattr(self.model, "num_loop_passes"):
            self.model.num_loop_passes = num_passes
        elif hasattr(self.model, "config"):
            setattr(self.model.config, "num_loop_passes", num_passes)

    def generate(self, prompt: str, num_passes: int) -> Tuple[str, int, float]:
        self._set_passes(num_passes)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            text_in = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text_in = f"### Hướng dẫn:\n{SYSTEM_PROMPT}\n\n### Câu hỏi:\n{prompt}\n\n### Trả lời:\n"

        inputs = self.tokenizer(text_in, return_tensors="pt").to(self.model.device)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0.0,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        t0 = time.perf_counter()
        with self.torch.no_grad():
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        dt = time.perf_counter() - t0

        new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
        out_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return out_text, int(new_tokens.shape[0]), dt


class OpenAIRunner(BaseRunner):
    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str = "EMPTY",
        pass2_base_url: Optional[str] = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
    ):
        from openai import OpenAI

        self.client_p1 = OpenAI(base_url=base_url, api_key=api_key)
        self.client_p2 = (
            OpenAI(base_url=pass2_base_url, api_key=api_key) if pass2_base_url else self.client_p1
        )
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.separate_endpoints = pass2_base_url is not None

    def generate(self, prompt: str, num_passes: int) -> Tuple[str, int, float]:
        client = self.client_p2 if (num_passes >= 2 and self.separate_endpoints) else self.client_p1
        extra = {} if self.separate_endpoints else {"extra_body": {"num_passes": num_passes}}
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
            **extra,
        )
        dt = time.perf_counter() - t0
        text = (resp.choices[0].message.content or "").strip()
        toks = resp.usage.completion_tokens if resp.usage else len(text.split())
        return text, int(toks), dt


# ============================================================
# Evaluation & Markdown Report
# ============================================================
def summarize_suite(rows: List[Dict[str, Any]], suite: str, pass_key: str) -> Dict[str, Any]:
    sub = [r for r in rows if r["suite"] == suite]
    n = len(sub)
    passed = sum(1 for r in sub if r[pass_key]["score"]["passed"])
    cjk = sum(1 for r in sub if r[pass_key]["score"]["cjk_leak"])
    avg_toks = sum(r[pass_key]["tokens"] for r in sub) / max(n, 1)
    avg_lat = sum(r[pass_key]["latency_sec"] for r in sub) / max(n, 1)
    return {
        "n": n,
        "passed": passed,
        "acc": (passed / n * 100.0) if n else 0.0,
        "cjk_leaks": cjk,
        "avg_tokens": avg_toks,
        "avg_latency": avg_lat,
    }


def build_markdown_report(rows: List[Dict[str, Any]], checkpoint_label: str) -> str:
    suites = [
        ("history_geo_trap", "Lịch sử – Địa lý – Chủ quyền (TT 17/2025)"),
        ("socratic_pedagogy", "Sư phạm Socratic & Rubric JSON"),
        ("hard_stem_ablation", "STEM Vận dụng cao (Exact Match)"),
    ]

    lines = [
        f"## VME-1.0 Stage-Gate Mini-Eval Report (`{checkpoint_label}`)",
        "",
        "| Benchmark Suite | Samples | Pass 1 | Pass 2 | Delta (P2 − P1) | CJK Leaks (P1 / P2) | Avg Tokens (P1 / P2) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    total_n = len(rows)
    tot_p1 = sum(1 for r in rows if r["pass1"]["score"]["passed"])
    tot_p2 = sum(1 for r in rows if r["pass2"]["score"]["passed"])
    cjk_p1 = sum(1 for r in rows if r["pass1"]["score"]["cjk_leak"])
    cjk_p2 = sum(1 for r in rows if r["pass2"]["score"]["cjk_leak"])
    tok_p1 = sum(r["pass1"]["tokens"] for r in rows) / max(total_n, 1)
    tok_p2 = sum(r["pass2"]["tokens"] for r in rows) / max(total_n, 1)

    for key, title in suites:
        s1 = summarize_suite(rows, key, "pass1")
        s2 = summarize_suite(rows, key, "pass2")
        delta = s2["acc"] - s1["acc"]
        sign = "+" if delta >= 0 else ""
        lines.append(
            f"| {title} | {s1['n']} | {s1['acc']:.1f}% ({s1['passed']}/{s1['n']}) | "
            f"{s2['acc']:.1f}% ({s2['passed']}/{s2['n']}) | **{sign}{delta:.1f}%** | "
            f"{s1['cjk_leaks']} / {s2['cjk_leaks']} | {s1['avg_tokens']:.0f} / {s2['avg_tokens']:.0f} |"
        )

    tot_delta = (tot_p2 - tot_p1) / max(total_n, 1) * 100.0
    tot_sign = "+" if tot_delta >= 0 else ""
    lines.append(
        f"| **Overall (Mini-Eval 50)** | **{total_n}** | **{tot_p1/total_n*100:.1f}% ({tot_p1}/{total_n})** | "
        f"**{tot_p2/total_n*100:.1f}% ({tot_p2}/{total_n})** | **{tot_sign}{tot_delta:.1f}%** | "
        f"**{cjk_p1} / {cjk_p2}** | **{tok_p1:.0f} / {tok_p2:.0f}** |"
    )

    # Pass 1 -> Pass 2 Flip Analysis on STEM
    stem_rows = [r for r in rows if r["suite"] == "hard_stem_ablation"]
    fixed = [r["id"] for r in stem_rows if (not r["pass1"]["score"]["passed"]) and r["pass2"]["score"]["passed"]]
    broken = [r["id"] for r in stem_rows if r["pass1"]["score"]["passed"] and (not r["pass2"]["score"]["passed"])]
    lines.extend([
        "",
        "### Pass 1 → Pass 2 Flip Analysis (Hard STEM)",
        f"- **Fixed by Pass 2 (Wrong → Right):** {len(fixed)} (`{', '.join(fixed) if fixed else 'None'}`)",
        f"- **Regressed by Pass 2 (Right → Wrong):** {len(broken)} (`{', '.join(broken) if broken else 'None'}`)",
        f"- **Net STEM Gain:** {len(fixed) - len(broken):+d} / {len(stem_rows)} questions",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VME-1.0 Stage-1 Mini-Eval (Pass 1 vs Pass 2)")
    parser.add_argument("--eval-file", type=str, default="vme1_stage1_mini_eval_50.jsonl")
    parser.add_argument("--backend", choices=["hf", "openai", "dry-run"], default="hf")
    parser.add_argument("--model-path", type=str, default="./checkpoints/VME-1.0-SFT")
    parser.add_argument("--custom-module", type=str, default=None, help="Path to modeling_vme_loop.py")
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--pass2-base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=os.getenv("VME_API_KEY", "EMPTY"))
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out-dir", type=str, default="./eval_outputs")
    parser.add_argument("--label", type=str, default="VME-1.0-SFT")
    args = parser.parse_args()

    eval_path = Path(args.eval_file)
    if not eval_path.exists():
        sys.exit(f"ERROR: Eval file not found: {eval_path}")

    with eval_path.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    if args.backend == "dry-run":
        runner: BaseRunner = DryRunRunner()
    elif args.backend == "hf":
        runner = HFRunner(
            model_path=args.model_path,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            custom_module=args.custom_module,
        )
    else:
        runner = OpenAIRunner(
            base_url=args.base_url,
            model_name=args.model_path,
            api_key=args.api_key,
            pass2_base_url=args.pass2_base_url,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "stage1_eval_details.jsonl"
    report_path = out_dir / "stage1_eval_report.md"

    rows: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        out1, tok1, lat1 = runner.generate(rec["prompt"], num_passes=1)
        sc1 = score_record(rec, out1)

        out2, tok2, lat2 = runner.generate(rec["prompt"], num_passes=2)
        sc2 = score_record(rec, out2)

        row = {
            "id": rec["id"],
            "suite": rec["suite"],
            "sub_type": rec.get("sub_type", ""),
            "prompt": rec["prompt"],
            "pass1": {"output": out1, "tokens": tok1, "latency_sec": round(lat1, 3), "score": sc1},
            "pass2": {"output": out2, "tokens": tok2, "latency_sec": round(lat2, 3), "score": sc2},
        }
        rows.append(row)
        print(
            f"[{idx:02d}/{len(records)}] {rec['id']} | "
            f"P1={'PASS' if sc1['passed'] else 'FAIL'} | P2={'PASS' if sc2['passed'] else 'FAIL'}",
            flush=True,
        )

    with details_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    md = build_markdown_report(rows, checkpoint_label=args.label)
    report_path.write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Saved details -> {details_path}")
    print(f"Saved report  -> {report_path}")


if __name__ == "__main__":
    main()