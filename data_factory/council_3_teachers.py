"""Async 3-Teacher Council Data Factory with 2/3 Majority Vote & Rejection Sampling.

Council Members (all OpenAI-compatible APIs configured strictly via `.env`):
  - TEACHER_1: DeepSeek-V4.1-Flash-1017 via Microsoft Foundry API (STEM, Vision/Graphs, Code)
  - TEACHER_2: Qwen4-35B-A3B via vLLM on AWS g7e.4xlarge spot (`flamo.aisolofounder.dev`)
  - TEACHER_3: openai/gpt-oss-120b via vLLM on 1x H100 NVL 94GB (Goweather Learning / nVidia-DLI)

Hard Data Rules Enforced:
  1. STEM / English / Socratic: Async fan-out to all 3 teachers -> answer equivalence
     (exact + SymPy algebraic) -> Majority Vote >= 2/3 -> Rejection Sampling (JSON rubric,
     zero CJK leakage, Sovereignty Guardrail).
  2. History / Geography / GDCD: STRICTLY blocks parametric-memory generation by DeepSeek/Qwen.
     Forces Grounded-QA anchored in local SGK RAG (`build_sgk_rag.py`) and validates every
     year/fact via `sovereignty_guardrail.py`.
  3. SFT Mix Builder: Assembles exact 75% `<think>` reasoning + 15% direct concise + 10% replay.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
import sympy as sp
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from data_factory.build_sgk_rag import SGKRAGStore
from data_factory.sovereignty_guardrail import (
    is_grounded_social_subject,
    validate_text,
)


class RubricJSONSchema(BaseModel):
    """Canonical structured pedagogical rubric validated during Rejection Sampling."""

    final_answer: str = Field(..., min_length=1)
    steps: list[str] = Field(default_factory=list)
    rubric_score_max: float = Field(default=1.0, ge=0.0)
    pedagogical_hint: str = Field(default="")


@dataclass
class TeacherEndpoint:
    slot: str
    name: str
    base_url: str
    api_key: str
    model: str
    role: str
    timeout_seconds: float = 120.0

    @classmethod
    def load_council_from_env(cls) -> list["TeacherEndpoint"]:
        load_dotenv()
        specs = [
            ("TEACHER_1", "DeepSeek-V4.1-Flash-1017", "STEM / Vision / Code"),
            ("TEACHER_2", "Qwen4-35B-A3B", "Vietnamese / Long-Context / Multimodal"),
            ("TEACHER_3", "gpt-oss-120b", "Independent Arbiter / JSON / Socratic"),
        ]
        teachers: list[TeacherEndpoint] = []
        for slot, default_name, role in specs:
            base_url = (
                os.getenv(f"{slot}_INFERENCE_URL", "").strip()
                or os.getenv(f"{slot}_OPENAI_BASE_URL", "").strip()
                or os.getenv(f"{slot}_BASE_URL", "").strip()
            ).rstrip("/")
            api_key = os.getenv(f"{slot}_API_KEY", "").strip()
            model = os.getenv(f"{slot}_MODEL", default_name).strip()
            name = os.getenv(f"{slot}_NAME", default_name).strip()
            teachers.append(
                cls(
                    slot=slot,
                    name=name,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    role=role,
                )
            )
        return teachers


@dataclass
class TeacherResponse:
    teacher_slot: str
    teacher_name: str
    raw_text: str
    extracted_answer: str
    canonical_answer: str
    json_valid: bool
    guardrail_passed: bool
    guardrail_violations: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class ConsensusDecision:
    sample_id: str
    accepted: bool
    reason: str
    votes_for_winner: int
    total_valid_teachers: int
    winning_answer: str
    winning_teacher: str
    winning_response: str
    teacher_responses: list[TeacherResponse] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_BOXED_RE = re.compile(r"\\boxed\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}")
_ANSWER_LINE_RE = re.compile(
    r"(?:đáp\s*án(?:\s*cuối\s*cùng)?|kết\s*quả|final\s*answer)\s*[:：]\s*([^\n]+)",
    re.IGNORECASE,
)
_JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_rubric(text: str) -> tuple[RubricJSONSchema | None, str | None]:
    """Extract and validate `RubricJSONSchema` from fenced JSON or standalone JSON text."""
    candidate: str | None = None
    m = _JSON_BLOCK_RE.search(text)
    if m:
        candidate = m.group(1)
    else:
        stripped = text.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            candidate = stripped
    if not candidate:
        return None, "No JSON block found"
    try:
        parsed = json.loads(candidate)
        return RubricJSONSchema.model_validate(parsed), None
    except (json.JSONDecodeError, ValidationError) as exc:
        return None, str(exc)


def extract_final_answer(text: str) -> str:
    """Extract final answer from JSON rubric, LaTeX `\\boxed{...}`, or `Đáp án:` line."""
    rubric, _ = extract_json_rubric(text)
    if rubric is not None and rubric.final_answer.strip():
        return rubric.final_answer.strip()

    boxed = _BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].strip()

    ans_lines = _ANSWER_LINE_RE.findall(text)
    if ans_lines:
        return ans_lines[-1].strip().rstrip(".")

    # Fallback to last non-empty line outside <think>
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def canonicalize_answer(answer: str) -> str:
    """Normalize answers using SymPy equivalence for math/numeric expressions and string cleanup."""
    s = answer.strip()
    if not s:
        return ""
    # Strip surrounding LaTeX math delimiters
    s = s.strip("$").strip().rstrip(".")
    # Extract trailing mathematical conclusion after Vietnamese "là" / "bằng" prose
    m_prose = re.search(r"(?:^|\s)(?:là|bằng)\s+([^\n.;]{1,40})$", s, re.IGNORECASE)
    if m_prose:
        s = m_prose.group(1).strip().strip("$").strip()
    # Strip single-variable assignment prefix like "x = 3" -> "3"
    m_assign = re.fullmatch(r"[a-zA-Z]\w?\s*=\s*(.+)", s)
    if m_assign:
        s = m_assign.group(1).strip().strip("$").strip()
    # Multiple-choice letter (A/B/C/D) — check BEFORE physical unit stripping (so "Đáp án A" != Ampere)
    mc = re.fullmatch(r"(?:đáp\s*án\s*)?([A-D])\.?", s, re.IGNORECASE)
    if mc:
        return mc.group(1).upper()

    # Strip trailing approximate expansion like "2*sqrt(3) ≈ 3,46" -> "2*sqrt(3)"
    if "≈" in s:
        s = s.split("≈", 1)[0].strip()
    # Strip common trailing SI/VN physical units ONLY when following a digit or closing paren
    s = re.sub(
        r"(?<=[\d\)])\s*(?:mol|gam|kg|kj|cm/s|m/s|rad/s|cm|mm|km|giây|atm|lít|hz|ohm|ngày|g|j|m|s|a|v|n|l|ω|%)$",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    # Convert Unicode radical 2√3 -> 2*sqrt(3), √5 -> sqrt(5)
    s_math = re.sub(r"(\d)\s*√\s*(\d+)", r"\1*sqrt(\2)", s)
    s_math = re.sub(r"√\s*(\d+)", r"sqrt(\1)", s_math)
    # Convert simple LaTeX \frac{a}{b} -> (a)/(b) and \sqrt{a} -> sqrt(a)
    s_math = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s_math)
    s_math = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s_math)
    s_math = s_math.replace("\\cdot", "*").replace("\\times", "*").replace(",", ".")
    s_math = s_math.replace("^", "**")

    # THPT True/False 4-statement pattern e.g. "Đ-S-Đ-S" or "T, F, T, F"
    tf = re.findall(r"\b(Đ|S|Đúng|Sai|True|False|T|F)\b", s, re.IGNORECASE)
    if len(tf) == 4 and len(s) <= 40:
        mapped = ["T" if tok.lower() in ("đ", "đúng", "true", "t") else "F" for tok in tf]
        return "-".join(mapped)

    # Attempt symbolic simplification with SymPy
    try:
        expr = sp.sympify(s_math)
        simplified = sp.simplify(expr)
        if simplified.is_number:
            val = float(simplified.evalf())
            if abs(val - round(val)) < 1e-9:
                return str(int(round(val)))
            return f"{val:.6g}"
        return str(simplified)
    except Exception:
        return re.sub(r"\s+", " ", s.lower()).strip(" .;")


def answers_equivalent(ans_a: str, ans_b: str) -> bool:
    """Check exact or SymPy symbolic equivalence between two extracted answers."""
    ca = canonicalize_answer(ans_a)
    cb = canonicalize_answer(ans_b)
    if not ca or not cb:
        return False
    if ca == cb:
        return True
    try:
        ea = sp.sympify(ca)
        eb = sp.sympify(cb)
        if sp.simplify(ea - eb) == 0:
            return True
        if ea.is_number and eb.is_number:
            va = float(ea.evalf())
            vb = float(eb.evalf())
            return abs(va - vb) <= max(1e-2, 1e-3 * max(abs(va), abs(vb)))
        return False
    except Exception:
        return False


def resolve_majority_vote(
    sample_id: str,
    responses: list[TeacherResponse],
    *,
    min_votes: int = 2,
    require_json_rubric: bool = False,
) -> ConsensusDecision:
    """Apply 2/3 Majority Vote + Rejection Sampling across Teacher outputs."""
    valid_candidates: list[TeacherResponse] = []
    for resp in responses:
        if resp.error:
            continue
        if not resp.guardrail_passed:
            continue
        if require_json_rubric and not resp.json_valid:
            continue
        if not resp.canonical_answer:
            continue
        valid_candidates.append(resp)

    if len(valid_candidates) < min_votes:
        return ConsensusDecision(
            sample_id=sample_id,
            accepted=False,
            reason=(
                f"Insufficient valid teachers after rejection sampling "
                f"({len(valid_candidates)} < {min_votes})."
            ),
            votes_for_winner=0,
            total_valid_teachers=len(valid_candidates),
            winning_answer="",
            winning_teacher="",
            winning_response="",
            teacher_responses=responses,
        )

    # Cluster equivalent answers via SymPy/canonical equivalence
    clusters: list[list[TeacherResponse]] = []
    for cand in valid_candidates:
        placed = False
        for cluster in clusters:
            if answers_equivalent(cand.canonical_answer, cluster[0].canonical_answer):
                cluster.append(cand)
                placed = True
                break
        if not placed:
            clusters.append([cand])

    clusters.sort(key=len, reverse=True)
    top_cluster = clusters[0]
    if len(top_cluster) < min_votes:
        return ConsensusDecision(
            sample_id=sample_id,
            accepted=False,
            reason=(
                f"No 2/3 majority consensus reached (largest cluster={len(top_cluster)} < {min_votes})."
            ),
            votes_for_winner=len(top_cluster),
            total_valid_teachers=len(valid_candidates),
            winning_answer="",
            winning_teacher="",
            winning_response="",
            teacher_responses=responses,
        )

    # Prefer JSON-valid or Teacher 3 (arbiter) / Teacher 2 (Vietnamese) among winning votes
    preferred_order = {"TEACHER_3": 0, "TEACHER_2": 1, "TEACHER_1": 2}
    top_cluster.sort(key=lambda r: (0 if r.json_valid else 1, preferred_order.get(r.teacher_slot, 9)))
    winner = top_cluster[0]

    return ConsensusDecision(
        sample_id=sample_id,
        accepted=True,
        reason=f"Consensus {len(top_cluster)}/{len(responses)} accepted.",
        votes_for_winner=len(top_cluster),
        total_valid_teachers=len(valid_candidates),
        winning_answer=winner.canonical_answer,
        winning_teacher=winner.teacher_name,
        winning_response=winner.raw_text,
        teacher_responses=responses,
    )


def build_system_prompt(
    subject: str,
    *,
    mode: str = "think",
    require_json_rubric: bool = False,
    rag_context: str = "",
) -> str:
    """Build domain-safe system prompt enforcing GDPT 2018 pedagogy and RAG grounding."""
    base_rules = [
        "Bạn là giáo viên chuẩn GDPT 2018 Việt Nam. Trả lời bằng tiếng Việt thuần khiết, tuyệt đối không lẫn ký tự chữ Hán.",
    ]
    if mode == "think":
        base_rules.append("Trình bày suy luận súc tích trong cặp thẻ <think>...</think>, sau đó đưa ra lời giải sư phạm rõ ràng.")
    else:
        base_rules.append("Trả lời trực tiếp, ngắn gọn, chính xác, không dùng thẻ <think>.")

    if require_json_rubric:
        base_rules.append(
            "Cuối câu trả lời bắt buộc có khối ```json {\"final_answer\": \"...\", \"steps\": [...], "
            "\"rubric_score_max\": 1.0, \"pedagogical_hint\": \"...\"} ```. "
            "Trong đó `final_answer` chỉ ghi giá trị/biểu thức rút gọn cuối cùng (ví dụ: \"3\", \"1/2\", \"A\", \"Đ-S-Đ-S\"), không viết cả câu dài."
        )

    if is_grounded_social_subject(subject):
        base_rules.append(
            "QUY TẮC TỐI THƯỢNG LỊCH SỬ - ĐỊA LÝ - GDCD: Chỉ sử dụng duy nhất thông tin có trong "
            "NGUỒN SGK ĐƯỢC CUNG CẤP bên dưới. Tuyệt đối KHÔNG bịa thêm mốc năm hay sự kiện ngoài nguồn. "
            "Nếu nguồn không chứa thông tin, phải từ chối trả lời rõ ràng."
        )
        if rag_context:
            base_rules.append(f"\nNGUỒN SGK ĐƯỢC CUNG CẤP:\n{rag_context}")

    return "\n".join(base_rules)


async def _query_single_teacher(
    client: httpx.AsyncClient,
    teacher: TeacherEndpoint,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1536,
    max_retries: int = 3,
) -> tuple[str, str | None]:
    if not teacher.base_url or not teacher.api_key or teacher.api_key == "REPLACE_ME":
        return "", f"{teacher.slot} endpoint/key not configured in environment."

    base = teacher.base_url.strip()
    if base.rstrip("/").endswith("/chat/completions") or "?api-version=" in base or "&api-version=" in base:
        url = base
    else:
        url = f"{base.rstrip('/')}/chat/completions"

    headers = {
        "Authorization": f"Bearer {teacher.api_key}",
        "Content-Type": "application/json",
    }
    if "services.ai.azure.com" in base.lower():
        headers["api-key"] = teacher.api_key
    payload = {
        "model": teacher.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    last_err = ""
    for attempt in range(max_retries):
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=teacher.timeout_seconds)
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            return str(text), None
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < max_retries:
                await asyncio.sleep(1.5 * (2**attempt))
    return "", last_err


def strip_gpt_oss_harmony_prefix(text: str) -> str:
    """Strip raw `openai/gpt-oss-120b` Harmony analysis channel (`analysis...assistantfinal`)."""
    if "assistantfinal" in text:
        return text.split("assistantfinal", 1)[1].strip()
    return text.strip()


def load_teacher3_offline_cache(cache_path: str | Path) -> dict[str, str]:
    """Load Method-A offline H100 `teacher3_outputs.jsonl` keyed by sample ID."""
    path = Path(cache_path)
    cache: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            sample_id = str(rec.get("id", "")).strip()
            raw_text = strip_gpt_oss_harmony_prefix(str(rec.get("raw_text", rec.get("response", ""))))
            if sample_id and raw_text:
                cache[sample_id] = raw_text
    return cache


class CouncilOfThreeTeachers:
    """Async orchestrator for the 3-Teacher Council with RAG isolation & Rejection Sampling."""

    def __init__(
        self,
        teachers: list[TeacherEndpoint],
        *,
        rag_store: SGKRAGStore | None = None,
        concurrency: int = 8,
        teacher3_offline_cache: dict[str, str] | None = None,
    ) -> None:
        self.teachers = teachers
        self.rag_store = rag_store
        self._sem = asyncio.Semaphore(concurrency)
        self.teacher3_offline_cache = teacher3_offline_cache

    async def process_sample(
        self,
        client: httpx.AsyncClient,
        sample: dict[str, Any],
    ) -> ConsensusDecision:
        sample_id = str(sample.get("id", "unknown"))
        prompt = str(sample["prompt"])
        subject = str(sample.get("subject", "toan"))
        mode = str(sample.get("mode", "think"))
        require_json = bool(sample.get("require_json_rubric", False))
        rag_context = str(sample.get("rag_context", "")).strip()
        citations: list[dict[str, Any]] = list(sample.get("citations", []))

        # Hard domain rule: History / Geography / GDCD MUST have SGK RAG context
        if is_grounded_social_subject(subject):
            if not rag_context and self.rag_store is not None:
                rag_context, citations = self.rag_store.format_grounded_context(
                    prompt, subject=subject, top_k=3
                )
            if not rag_context:
                return ConsensusDecision(
                    sample_id=sample_id,
                    accepted=False,
                    reason=(
                        "BLOCKED: History/Geography/GDCD sample has no SGK RAG context. "
                        "Parametric generation by DeepSeek/Qwen is strictly forbidden."
                    ),
                    votes_for_winner=0,
                    total_valid_teachers=0,
                    winning_answer="",
                    winning_teacher="",
                    winning_response="",
                    citations=[],
                )

        sys_prompt = build_system_prompt(
            subject,
            mode=mode,
            require_json_rubric=require_json,
            rag_context=rag_context,
        )
        user_content: Any = prompt
        if sample.get("image_url"):
            user_content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": sample["image_url"]}},
            ]

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ]

        async def _resolve_teacher(teacher: TeacherEndpoint) -> tuple[str, str | None]:
            if (
                teacher.slot == "TEACHER_3"
                and self.teacher3_offline_cache is not None
                and sample_id in self.teacher3_offline_cache
            ):
                return self.teacher3_offline_cache[sample_id], None
            return await _query_single_teacher(client, teacher, messages)

        async with self._sem:
            raw_results = await asyncio.gather(*[_resolve_teacher(t) for t in self.teachers])

        teacher_responses: list[TeacherResponse] = []
        for teacher, (raw_text, err) in zip(self.teachers, raw_results):
            if err:
                teacher_responses.append(
                    TeacherResponse(
                        teacher_slot=teacher.slot,
                        teacher_name=teacher.name,
                        raw_text="",
                        extracted_answer="",
                        canonical_answer="",
                        json_valid=False,
                        guardrail_passed=False,
                        error=err,
                    )
                )
                continue

            rubric, _ = extract_json_rubric(raw_text)
            extracted = extract_final_answer(raw_text)
            canonical = canonicalize_answer(extracted)
            g_res = validate_text(
                raw_text,
                prompt=prompt,
                subject=subject,
                rag_context=rag_context,
                allow_cjk=bool(sample.get("allow_cjk", False)),
                require_rag_for_social=True,
            )
            teacher_responses.append(
                TeacherResponse(
                    teacher_slot=teacher.slot,
                    teacher_name=teacher.name,
                    raw_text=raw_text,
                    extracted_answer=extracted,
                    canonical_answer=canonical,
                    json_valid=rubric is not None,
                    guardrail_passed=g_res.passed,
                    guardrail_violations=[v.code for v in g_res.violations],
                )
            )

        decision = resolve_majority_vote(
            sample_id=sample_id,
            responses=teacher_responses,
            min_votes=2,
            require_json_rubric=require_json,
        )
        decision.citations = citations
        return decision


def build_sft_curriculum_mix(
    think_samples: list[dict[str, Any]],
    direct_samples: list[dict[str, Any]],
    replay_samples: list[dict[str, Any]],
    *,
    total_size: int | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct the exact 75% `<think>` + 15% direct concise + 10% replay SFT dataset."""
    if total_size is None:
        # Compute largest dataset respecting exact 75/15/10 proportions without oversampling
        max_total = min(
            int(len(think_samples) / 0.75) if think_samples else 0,
            int(len(direct_samples) / 0.15) if direct_samples else 0,
            int(len(replay_samples) / 0.10) if replay_samples else 0,
        )
        total_size = max_total

    n_think = int(round(total_size * 0.75))
    n_direct = int(round(total_size * 0.15))
    n_replay = total_size - n_think - n_direct

    if n_think > len(think_samples) or n_direct > len(direct_samples) or n_replay > len(replay_samples):
        raise ValueError(
            f"Requested SFT mix ({n_think} think, {n_direct} direct, {n_replay} replay) exceeds "
            f"available pools ({len(think_samples)}, {len(direct_samples)}, {len(replay_samples)})."
        )

    rng = random.Random(seed)
    chosen_think = [dict(x, mix_bucket="think_reasoning") for x in rng.sample(think_samples, n_think)]
    chosen_direct = [dict(x, mix_bucket="direct_concise") for x in rng.sample(direct_samples, n_direct)]
    chosen_replay = [dict(x, mix_bucket="replay_preservation") for x in rng.sample(replay_samples, n_replay)]

    mixed = chosen_think + chosen_direct + chosen_replay
    rng.shuffle(mixed)

    counts = Counter(item["mix_bucket"] for item in mixed)
    actual_total = len(mixed)
    stats = {
        "total": actual_total,
        "counts": dict(counts),
        "ratios": {k: round(v / actual_total, 4) for k, v in counts.items()} if actual_total else {},
    }
    return mixed, stats


async def run_council_pipeline(
    prompts_path: Path,
    output_path: Path,
    rejected_path: Path,
    rag_db_path: Path | None = None,
    concurrency: int = 8,
    teacher3_offline_cache_path: Path | None = None,
) -> dict[str, Any]:
    teachers = TeacherEndpoint.load_council_from_env()
    rag_store = SGKRAGStore(rag_db_path) if rag_db_path and rag_db_path.exists() else None
    teacher3_cache = (
        load_teacher3_offline_cache(teacher3_offline_cache_path)
        if teacher3_offline_cache_path and teacher3_offline_cache_path.exists()
        else None
    )
    council = CouncilOfThreeTeachers(
        teachers,
        rag_store=rag_store,
        concurrency=concurrency,
        teacher3_offline_cache=teacher3_cache,
    )

    # Support resumable generation by skipping already-written sample IDs
    done_ids: set[str] = set()
    for p in (output_path, rejected_path):
        if p.exists():
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        done_ids.add(str(json.loads(line).get("id", "")))

    samples: list[dict[str, Any]] = []
    with prompts_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            item.setdefault("id", f"sample-{idx}")
            if str(item["id"]) not in done_ids:
                samples.append(item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)

    accepted_count = 0
    rejected_count = 0

    async def _run_one(
        client: httpx.AsyncClient, sample_item: dict[str, Any]
    ) -> tuple[dict[str, Any], ConsensusDecision]:
        dec = await council.process_sample(client, sample_item)
        return sample_item, dec

    async with httpx.AsyncClient() as client:
        tasks = [asyncio.create_task(_run_one(client, s)) for s in samples]
        for coro in asyncio.as_completed(tasks):
            sample, decision = await coro
            if decision.accepted:
                accepted_count += 1
                record = {
                    "id": decision.sample_id,
                    "prompt": sample.get("prompt", ""),
                    "subject": sample.get("subject", "toan"),
                    "response": decision.winning_response,
                    "final_answer": decision.winning_answer,
                    "winning_teacher": decision.winning_teacher,
                    "votes": decision.votes_for_winner,
                    "citations": decision.citations,
                    "rag_context": sample.get("rag_context", ""),
                }
                with output_path.open("a", encoding="utf-8") as out_fh:
                    out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            else:
                rejected_count += 1
                with rejected_path.open("a", encoding="utf-8") as rej_fh:
                    rej_fh.write(json.dumps(decision.to_dict(), ensure_ascii=False) + "\n")

    return {
        "processed_new": len(samples),
        "skipped_existing": len(done_ids),
        "accepted": accepted_count,
        "rejected": rejected_count,
        "output_path": str(output_path),
        "rejected_path": str(rejected_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VME-1.0 3-Teacher Council Data Factory.")
    parser.add_argument("--prompts", required=True, help="Input prompts JSONL.")
    parser.add_argument("--output", required=True, help="Accepted consensus samples JSONL.")
    parser.add_argument("--rejected", default="", help="Rejected audit log JSONL.")
    parser.add_argument("--rag-db", default="", help="Path to local SGK SQLite FTS5 RAG store.")
    parser.add_argument(
        "--teacher3-offline-cache",
        default="",
        help="Optional path to offline H100 Teacher-3 JSONL (`teacher3_outputs.jsonl`, Method A).",
    )
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()

    out_path = Path(args.output)
    rej_path = Path(args.rejected) if args.rejected else out_path.with_suffix(".rejected.jsonl")
    rag_path = Path(args.rag_db) if args.rag_db else None
    t3_cache_path = Path(args.teacher3_offline_cache) if args.teacher3_offline_cache else None

    summary = asyncio.run(
        run_council_pipeline(
            prompts_path=Path(args.prompts),
            output_path=out_path,
            rejected_path=rej_path,
            rag_db_path=rag_path,
            concurrency=args.concurrency,
            teacher3_offline_cache_path=t3_cache_path,
        )
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
