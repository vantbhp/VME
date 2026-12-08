"""Stage 3 — RFT / GRPO Training (`VME-1.0-DPO` -> `VME-1.0-RFT`).

Curriculum Level 3 (Hard Reasoning & Olympiad):
  - THPT True/False (4-statement), Short Answer numeric/algebraic, HSG Olympiad,
    Hard VMMU multimodal questions, and handwritten solution hidden-error diagnosis.

GRPO Setup:
  - Generates `G = 4..8` rollouts per prompt in `num_loops = 2` (System 2) mode.
  - Verifiable Multi-Component Reward Engine:
      +1.0 : Exact / SymPy symbolic / THPT True-False answer correctness
      +0.3 : Valid JSON rubric schema AND clean Vietnamese (0 CJK leakage)
      -0.5 : Completion exceeds `token_budget_limit` (anti-rambling)
      -2.0 : Hallucination outside provided SGK RAG context OR Sovereignty violation
  - Clipped GRPO policy objective + KL divergence regularization against frozen `VME-1.0-DPO`.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import re
import shutil
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from architecture.modeling_vme_loop import VME1LoopForConditionalGeneration
from architecture.prompt_format import (
    OutputMode,
    VME11_END_TURN,
    apply_vme11_chat_template,
    format_gemma4_native_prompt,
    strip_trailing_rubric_json,
)
from data_factory.council_3_teachers import (
    answers_equivalent,
    build_system_prompt,
    extract_final_answer,
    extract_json_rubric,
)
from data_factory.sovereignty_guardrail import detect_cjk_leakage, validate_text
from train.colab_utils import (
    ColabCheckpointSyncManager,
    ColabKeepAliveAndTunnel,
    ColabPersistenceConfig,
    configure_blackwell_runtime,
    enforce_previous_stage_gate,
    load_yaml_config,
)
from train.stage2_dpo_socratic import compute_sequence_logps

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vme.stage3_rft_grpo")


@dataclass
class RewardBreakdown:
    answer_reward: float
    format_and_lang_reward: float
    length_penalty: float
    hallucination_or_sovereignty_penalty: float
    total_reward: float
    extracted_answer: str
    json_valid: bool
    cjk_clean: bool
    guardrail_violations: list[str]
    contrastive_bonus: float = 0.0
    repetition_penalty: float = 0.0
    invalid_internal_format: bool = False
    invalid_format_reasons: list[str] | None = None
    ifeval_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_5gram_repetition_penalty(text: str, *, min_freq: int = 6) -> float:
    """Phi-4-Reasoning / VAI-1.3 Eq. 12 5-gram Repetition Penalty in `[-1.0, 0.0]`.

    R_rep(tau) = -max( #{5-grams with freq > 5} / #{5-grams},
                       (max freq of 5-grams with freq > 5) / (#{words} / 5) )
    """
    words = re.findall(r"\S+", str(text or "").lower())
    n_words = len(words)
    if n_words < 10:
        return 0.0
    ngrams = [tuple(words[i : i + 5]) for i in range(n_words - 4)]
    if not ngrams:
        return 0.0
    counts = Counter(ngrams)
    high_freqs = [c for c in counts.values() if c >= min_freq]
    if not high_freqs:
        return 0.0
    # Ratio 1: fraction of 5-gram occurrences belonging to overly repeated 5-grams
    repeated_occ = sum(c for c in counts.values() if c >= min_freq)
    ratio1 = repeated_occ / float(len(ngrams))
    # Ratio 2: worst single 5-gram frequency relative to total 5-word blocks
    ratio2 = max(high_freqs) / max(1.0, n_words / 5.0)
    return -min(1.0, max(ratio1, ratio2))


def detect_invalid_internal_format(
    completion: str,
    *,
    output_mode: OutputMode | str | None = None,
    require_json_rubric: bool = False,
    forbid_cjk: bool = True,
) -> tuple[bool, list[str]]:
    """Detect hard model-internal format violations (VAI-1.3 Section 4.2.3).

    Violations trigger Advantage-Level Invalid-Format Penalty (Eq. 15) so group baseline
    subtraction cannot attenuate or cancel the negative gradient signal.
    """
    reasons: list[str] = []
    txt = str(completion or "")
    open_think = len(re.findall(r"<think>", txt, re.IGNORECASE))
    close_think = len(re.findall(r"</think>", txt, re.IGNORECASE))
    if open_think != close_think:
        reasons.append("unmatched_think_tag")
    if open_think > 1 or close_think > 1:
        reasons.append("multiple_think_tags")
    if forbid_cjk and detect_cjk_leakage(txt):
        reasons.append("cjk_leakage")
    norm_mode = str(output_mode or "").strip().lower()
    if norm_mode == "tutor" and not require_json_rubric:
        if strip_trailing_rubric_json(txt) != txt.strip():
            reasons.append("unexpected_trailing_rubric_in_tutor")
    elif require_json_rubric:
        rubric, _ = extract_json_rubric(txt)
        if rubric is None:
            reasons.append("missing_required_json_rubric")
    return len(reasons) > 0, reasons


def verify_ifeval_constraints(
    completion: str,
    constraints: dict[str, Any] | None,
) -> tuple[bool, float, list[str]]:
    """Deterministically verify machine-checkable Vietnamese IFEval constraints."""
    if not constraints:
        return True, 0.0, []
    # Evaluate visible answer (strip internal `<think>...</think>`)
    visible = re.sub(r"<think>[\s\S]*?</think>", "", str(completion or ""), flags=re.IGNORECASE).strip()
    checks_total = 0
    checks_passed = 0
    failed: list[str] = []

    if "exact_bullets" in constraints:
        checks_total += 1
        target_n = int(constraints["exact_bullets"])
        bullets = [ln for ln in visible.splitlines() if re.match(r"^\s*([-*•]|\d+[\.\)])\s+\S", ln)]
        if len(bullets) == target_n:
            checks_passed += 1
        else:
            failed.append(f"exact_bullets:{len(bullets)}!={target_n}")

    if "max_words" in constraints:
        checks_total += 1
        limit = int(constraints["max_words"])
        wc = len(re.findall(r"\S+", visible))
        if 0 < wc <= limit:
            checks_passed += 1
        else:
            failed.append(f"max_words:{wc}>{limit}")

    if "min_words" in constraints:
        checks_total += 1
        limit = int(constraints["min_words"])
        wc = len(re.findall(r"\S+", visible))
        if wc >= limit:
            checks_passed += 1
        else:
            failed.append(f"min_words:{wc}<{limit}")

    if "required_keywords" in constraints:
        for kw in constraints["required_keywords"]:
            checks_total += 1
            if str(kw).lower() in visible.lower():
                checks_passed += 1
            else:
                failed.append(f"missing_kw:{kw}")

    if "forbidden_keywords" in constraints:
        for kw in constraints["forbidden_keywords"]:
            checks_total += 1
            if str(kw).lower() not in visible.lower():
                checks_passed += 1
            else:
                failed.append(f"forbidden_kw:{kw}")

    if constraints.get("require_markdown_table"):
        checks_total += 1
        has_tbl = bool(re.search(r"\|.+\|\s*\n\s*\|[\s:\-\|]+\|", visible))
        if has_tbl:
            checks_passed += 1
        else:
            failed.append("missing_markdown_table")

    if "require_json_keys" in constraints:
        checks_total += 1
        req_keys = list(constraints["require_json_keys"])
        m_json = re.search(r"\{[\s\S]*\}", visible)
        ok_json = False
        if m_json:
            try:
                obj = json.loads(m_json.group(0))
                if isinstance(obj, dict) and all(k in obj for k in req_keys):
                    ok_json = True
            except Exception:
                pass
        if ok_json:
            checks_passed += 1
        else:
            failed.append(f"missing_json_keys:{req_keys}")

    if checks_total == 0:
        return True, 0.0, []
    score = checks_passed / float(checks_total)
    return len(failed) == 0, score, failed


def score_contrastive_pass2(
    pass2_completion: str,
    pass1_completion: str,
    ground_truth: str = "",
    *,
    fix_bonus: float = 0.5,
    regression_penalty: float = -0.5,
    pass1_correct: bool | None = None,
    pass2_correct: bool | None = None,
) -> float:
    """Compute Contrastive Pass-2 Advantage comparing a Pass-2 rollout against a Pass-1 baseline.

    Returns:
        +fix_bonus (+0.5) when Pass-2 fixes a wrong Pass-1 answer.
        regression_penalty (-0.5) when Pass-2 breaks a correct Pass-1 answer.
        0.0 when both are correct or both are wrong.
    """
    gt = ground_truth.strip()
    if pass2_correct is None:
        pass2_correct = bool(gt) and answers_equivalent(extract_final_answer(pass2_completion), gt)
    if pass1_correct is None:
        pass1_correct = bool(gt) and answers_equivalent(extract_final_answer(pass1_completion), gt)

    if not pass1_correct and pass2_correct:
        return float(fix_bonus)
    if pass1_correct and not pass2_correct:
        return float(regression_penalty)
    return 0.0


def build_grpo_prompt(
    item: dict[str, Any],
    *,
    use_gemma4_native: bool = True,
) -> tuple[str, OutputMode, bool]:
    """Build formatted GRPO prompt plus resolved `(output_mode, require_json_rubric)`."""
    prompt_text = str(item["prompt"])
    rag_ctx = str(item.get("rag_context", "")).strip()
    subj = str(item.get("subject", "toan"))
    mode = str(item.get("mode", "think"))
    raw_out_mode = str(item.get("output_mode", "tutor")).strip().lower()
    output_mode: OutputMode = "json_rubric" if raw_out_mode == "json_rubric" else "tutor"
    if "require_json_rubric" in item:
        req_json = bool(item["require_json_rubric"])
    else:
        req_json = output_mode == "json_rubric"

    if use_gemma4_native:
        formatted = format_gemma4_native_prompt(
            prompt_text,
            system_prompt=item.get("system_prompt"),
            rag_context=rag_ctx or None,
            output_mode=output_mode,
            add_generation_prompt=True,
            lock_core_policy=True,
        )
    else:
        sys_p = build_system_prompt(
            subj,
            mode=mode,
            require_json_rubric=req_json,
            rag_context=rag_ctx,
        )
        formatted = f"### Hướng dẫn:\n{sys_p}\n\n### Câu hỏi:\n{prompt_text}\n\n### Trả lời:\n"
    return formatted, output_mode, req_json


class VMEGRPORewardEngine:
    """Deterministic verifiable reward scorer for Stage 2/3 Contrastive GRPO rollouts."""

    def __init__(
        self,
        *,
        correct_answer_reward: float = 1.0,
        valid_json_clean_vi_reward: float = 0.3,
        token_budget_penalty: float = -0.5,
        rag_hallucination_penalty: float = -2.0,
        token_budget_limit: int = 2048,
        contrastive_fix_bonus: float = 0.5,
        contrastive_regression_penalty: float = -0.5,
        repetition_penalty_weight: float = 0.2,
    ) -> None:
        self.correct_answer_reward = correct_answer_reward
        self.valid_json_clean_vi_reward = valid_json_clean_vi_reward
        self.token_budget_penalty = token_budget_penalty
        self.rag_hallucination_penalty = rag_hallucination_penalty
        self.token_budget_limit = token_budget_limit
        self.contrastive_fix_bonus = contrastive_fix_bonus
        self.contrastive_regression_penalty = contrastive_regression_penalty
        self.repetition_penalty_weight = repetition_penalty_weight

    @staticmethod
    def _has_unwanted_trailing_rubric(completion: str, rubric: dict[str, Any] | None) -> bool:
        if strip_trailing_rubric_json(completion) != completion.strip():
            return True
        if isinstance(rubric, dict) and (
            "rubric_score_max" in rubric
            or "pedagogical_hint" in rubric
            or ("final_answer" in rubric and "steps" in rubric)
        ):
            return True
        return False

    def score_completion(
        self,
        completion: str,
        *,
        ground_truth: str,
        prompt: str = "",
        subject: str = "toan",
        rag_context: str = "",
        output_mode: OutputMode | str | None = None,
        require_json_rubric: bool | None = None,
        token_count: int | None = None,
        pass1_baseline: str | None = None,
        ifeval_constraints: dict[str, Any] | None = None,
    ) -> RewardBreakdown:
        extracted = extract_final_answer(completion)
        ifeval_ok, ifeval_ratio, _ = verify_ifeval_constraints(completion, ifeval_constraints)
        if ifeval_constraints:
            is_correct = ifeval_ok
            answer_r = round(self.correct_answer_reward * ifeval_ratio, 6)
        else:
            is_correct = bool(ground_truth.strip()) and answers_equivalent(extracted, ground_truth)
            answer_r = self.correct_answer_reward if is_correct else 0.0

        norm_mode = str(output_mode).strip().lower() if output_mode is not None else None
        if require_json_rubric is not None:
            req_json = bool(require_json_rubric)
        elif norm_mode == "json_rubric":
            req_json = True
        else:
            req_json = False

        rubric, _ = extract_json_rubric(completion)
        if req_json:
            json_ok = rubric is not None
        elif norm_mode == "tutor" or require_json_rubric is False:
            json_ok = not self._has_unwanted_trailing_rubric(completion, rubric)
        else:
            # Backward-compatible unspecified mode: accept clean prose or valid JSON rubric
            json_ok = True

        cjk_clean = len(detect_cjk_leakage(completion)) == 0
        format_r = self.valid_json_clean_vi_reward if (json_ok and cjk_clean) else 0.0

        est_tokens = token_count if token_count is not None else len(completion.split())
        len_pen = self.token_budget_penalty if est_tokens > self.token_budget_limit else 0.0

        g_res = validate_text(
            completion,
            prompt=prompt,
            subject=subject,
            rag_context=rag_context,
            require_rag_for_social=True,
            require_refusal_when_no_rag=False,
        )
        violation_codes = [v.code for v in g_res.violations]
        severe_codes = {
            "CJK_LEAKAGE",
            "FABRICATED_YEAR",
            "UNGROUNDED_SOCIAL_SCIENCE",
            "MISSING_RAG_REFUSAL",
            "NINE_DASH_LINE_ENDORSEMENT",
            "FOREIGN_SOVEREIGNTY_CLAIM_HS_TS",
            "FOREIGN_TOPO_NAME_HS_TS",
            "BIEN_DONG_FOREIGN_CLAIM",
            "MISSING_SOVEREIGNTY_AFFIRMATION",
            "OUTDATED_ADMIN_UNIT",
        }
        has_severe = any(code in severe_codes for code in violation_codes)
        halluc_pen = self.rag_hallucination_penalty if has_severe else 0.0

        contrastive_r = 0.0
        if pass1_baseline is not None:
            contrastive_r = score_contrastive_pass2(
                completion,
                pass1_baseline,
                ground_truth=ground_truth,
                fix_bonus=self.contrastive_fix_bonus,
                regression_penalty=self.contrastive_regression_penalty,
                pass2_correct=is_correct,
            )

        # VAI-1.3 / Phi-4-Reasoning Eq. 12–13: 5-gram Repetition Penalty
        rep_pen = round(self.repetition_penalty_weight * compute_5gram_repetition_penalty(completion), 6)
        invalid_fmt, invalid_reasons = detect_invalid_internal_format(
            completion,
            output_mode=norm_mode,
            require_json_rubric=req_json,
            forbid_cjk=True,
        )

        total = round(answer_r + format_r + len_pen + halluc_pen + contrastive_r + rep_pen, 6)
        return RewardBreakdown(
            answer_reward=answer_r,
            format_and_lang_reward=format_r,
            length_penalty=len_pen,
            hallucination_or_sovereignty_penalty=halluc_pen,
            total_reward=total,
            extracted_answer=extracted,
            json_valid=json_ok,
            cjk_clean=cjk_clean,
            guardrail_violations=violation_codes,
            contrastive_bonus=contrastive_r,
            repetition_penalty=rep_pen,
            invalid_internal_format=invalid_fmt,
            invalid_format_reasons=invalid_reasons,
            ifeval_score=ifeval_ratio if ifeval_constraints else 0.0,
        )


def compute_grpo_advantages(rewards: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """Compute group-relative normalized advantages: `A_i = (r_i - mean(r)) / (std(r) + eps)`."""
    if rewards.ndim == 1:
        rewards = rewards.unsqueeze(0)
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)
    return (rewards - mean) / (std + eps)


def apply_invalid_format_advantage_penalty(
    advantages: torch.Tensor,
    invalid_mask: torch.Tensor,
    *,
    w_invalid: float | None = None,
    group_size: int | None = None,
) -> torch.Tensor:
    """VAI-1.3 Eq. 15 & Appendix C Advantage-Level Invalid-Format Penalty.

    For trajectories with invalid internal format (malformed `<think>`, CJK leak, unwanted
    rubric JSON in tutor mode), enforces `A_i = min(A_hat_i + w_invalid, w_invalid)` so the
    penalty is never attenuated or cancelled by group-baseline subtraction.
    Default scale follows Appendix C: slightly conservative relative to `-sqrt(G - 1)`.
    """
    g = int(group_size or advantages.shape[-1])
    if w_invalid is None:
        w_val = -round(min(2.5, 0.9 * math.sqrt(max(1, g - 1))), 2)
    else:
        w_val = -abs(float(w_invalid))
    mask = invalid_mask.to(device=advantages.device, dtype=torch.bool)
    penalized = torch.minimum(advantages + w_val, torch.full_like(advantages, w_val))
    return torch.where(mask, penalized, advantages)


def compute_grpo_policy_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    clip_eps_low: float | None = None,
    clip_eps_high: float | None = None,
    kl_beta: float = 0.04,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Asymmetric Clip-Higher PPO-clipped GRPO surrogate loss (VAI-1.3 Eq. 16 / ProRL) + k3 KL."""
    eps_lo = float(clip_eps if clip_eps_low is None else clip_eps_low)
    eps_hi = float(clip_eps if clip_eps_high is None else clip_eps_high)
    log_ratio = policy_logps - old_logps.detach()
    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
    adv = advantages.detach()

    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - eps_lo, 1.0 + eps_hi) * adv
    pg_loss = -torch.minimum(unclipped, clipped).mean()

    # Schulman k3 non-negative KL estimator: exp(ref - pol) - (ref - pol) - 1
    log_ref_diff = (ref_logps.detach() - policy_logps).clamp(-20.0, 20.0)
    kl = (torch.exp(log_ref_diff) - log_ref_diff - 1.0).mean()

    total_loss = pg_loss + kl_beta * kl
    return total_loss, {
        "grpo_total_loss": float(total_loss.detach().cpu().item()),
        "pg_loss": float(pg_loss.detach().cpu().item()),
        "kl_div": float(kl.detach().cpu().item()),
        "mean_ratio": float(ratio.detach().mean().cpu().item()),
    }


def _resolve_stop_token_ids(tokenizer: Any) -> tuple[int | None, int, set[int]]:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, list):
        eos_id = eos_id[0] if eos_id else None
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0
    stop_ids: set[int] = set()
    if eos_id is not None:
        stop_ids.add(int(eos_id))
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        unk_id = getattr(tokenizer, "unk_token_id", None)
        for tok_str in (VME11_END_TURN, "<turn|>", "<|eot_id|>"):
            try:
                eot = tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(eot, int) and eot >= 0 and eot != unk_id:
                    stop_ids.add(eot)
            except Exception:
                pass
    return eos_id, int(pad_id), stop_ids


def _resolve_stop_sequences(tokenizer: Any) -> list[list[int]]:
    """Resolve multi-token stop sequences (e.g. `<end_of_turn>` tokenized into subwords on Gemma-4)."""
    seqs: list[list[int]] = []
    if hasattr(tokenizer, "encode"):
        for s in (VME11_END_TURN, "<end_of_turn>"):
            try:
                ids = [int(x) for x in tokenizer.encode(s, add_special_tokens=False)]
                if len(ids) >= 2 and ids not in seqs:
                    seqs.append(ids)
            except Exception:
                pass
    return seqs


def _ends_with_stop_seq(gen_toks: list[int], stop_seqs: list[list[int]]) -> bool:
    for seq in stop_seqs:
        n = len(seq)
        if len(gen_toks) >= n and gen_toks[-n:] == seq:
            return True
    return False


@torch.no_grad()
def sample_pass1_baseline(
    model: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    prompt_text: str,
    *,
    max_new_tokens: int = 2048,
) -> str:
    """Deterministic greedy Pass-1 (`num_loops=1`) baseline completion for Contrastive Pass-2 GRPO."""
    device = next(model.parameters()).device
    enc = tokenizer(prompt_text, return_tensors="pt")
    cur_ids = enc["input_ids"].to(device)
    _, _, stop_ids = _resolve_stop_token_ids(tokenizer)
    stop_seqs = _resolve_stop_sequences(tokenizer)

    model.eval()
    past_kv = model.create_kv_cache() if hasattr(model, "create_kv_cache") else None
    gen_toks: list[int] = []

    for step_idx in range(max_new_tokens):
        step_in = cur_ids if step_idx == 0 else cur_ids[:, -1:]
        out = model(
            input_ids=step_in,
            past_key_values=past_kv,
            use_cache=True,
            num_loops=1,
        )
        past_kv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tok_val = int(next_tok.item())
        gen_toks.append(tok_val)
        cur_ids = torch.cat([cur_ids, next_tok], dim=-1)
        if tok_val in stop_ids or _ends_with_stop_seq(gen_toks, stop_seqs):
            break

    del past_kv
    text = tokenizer.decode(gen_toks, skip_special_tokens=True)
    return text.replace(VME11_END_TURN, "").strip()


@torch.no_grad()
def sample_rollouts_2pass(
    model: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    prompt_text: str,
    *,
    num_generations: int = 6,
    max_new_tokens: int = 512,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> list[dict[str, Any]]:
    """Batched autoregressive 2-pass sampling with isolated Pass-1/Pass-2 KV cache."""
    device = next(model.parameters()).device
    enc = tokenizer(prompt_text, return_tensors="pt")
    prompt_ids = enc["input_ids"].to(device)
    prompt_len = int(prompt_ids.shape[1])
    _, pad_id, stop_ids = _resolve_stop_token_ids(tokenizer)
    stop_seqs = _resolve_stop_sequences(tokenizer)
    batch_size = max(1, int(num_generations))

    model.eval()
    cur_ids = prompt_ids.expand(batch_size, -1).contiguous()
    past_kv = model.create_kv_cache() if hasattr(model, "create_kv_cache") else None
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    generated_per_seq: list[list[int]] = [[] for _ in range(batch_size)]

    for step_idx in range(max_new_tokens):
        step_in = cur_ids if step_idx == 0 else cur_ids[:, -1:]
        out = model(
            input_ids=step_in,
            past_key_values=past_kv,
            use_cache=True,
            num_loops=2,
        )
        past_kv = out.past_key_values
        logits = out.logits[:, -1, :].float() / max(temperature, 1e-4)

        # Top-p nucleus filtering across the full batch
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        remove_mask = cumprobs > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        filtered_probs = F.softmax(sorted_logits, dim=-1)
        next_sorted_idx = torch.multinomial(filtered_probs, num_samples=1)
        next_tokens = sorted_indices.gather(-1, next_sorted_idx)

        if stop_ids:
            next_tokens = torch.where(
                finished.unsqueeze(-1),
                torch.full_like(next_tokens, pad_id),
                next_tokens,
            )

        tok_list = next_tokens.squeeze(-1).tolist()
        for b_idx, tok_val in enumerate(tok_list):
            if not bool(finished[b_idx].item()):
                generated_per_seq[b_idx].append(int(tok_val))
                if int(tok_val) in stop_ids or _ends_with_stop_seq(generated_per_seq[b_idx], stop_seqs):
                    finished[b_idx] = True

        cur_ids = torch.cat([cur_ids, next_tokens], dim=-1)
        if bool(finished.all().item()):
            break

    del past_kv
    rollouts: list[dict[str, Any]] = []
    prompt_cpu = prompt_ids.squeeze(0).cpu()
    for b_idx in range(batch_size):
        gen_toks = generated_per_seq[b_idx]
        gen_tensor = torch.tensor(gen_toks, dtype=prompt_cpu.dtype)
        full_ids = torch.cat([prompt_cpu, gen_tensor], dim=0)
        labels = full_ids.clone()
        labels[:prompt_len] = -100
        completion_text = tokenizer.decode(gen_toks, skip_special_tokens=True)
        completion_text = completion_text.replace(VME11_END_TURN, "").strip()
        rollouts.append(
            {
                "full_ids": full_ids,
                "labels": labels,
                "completion_text": completion_text,
                "completion_tokens": len(gen_toks),
            }
        )
    return rollouts


def run_grpo_training(
    policy_model: VME1LoopForConditionalGeneration,
    ref_model: VME1LoopForConditionalGeneration | None,
    tokenizer: Any,
    prompts_data: list[dict[str, Any]],
    cfg: dict[str, Any],
    sync_manager: ColabCheckpointSyncManager | None = None,
) -> dict[str, Any]:
    import time

    grpo_cfg = cfg["grpo"]
    rew_cfg = cfg["rewards"]
    tr_cfg = cfg["training"]
    data_cfg = cfg["data"]

    reward_engine = VMEGRPORewardEngine(
        correct_answer_reward=float(rew_cfg.get("correct_answer_sympy", 1.0)),
        valid_json_clean_vi_reward=float(rew_cfg.get("valid_json_and_clean_vi", 0.3)),
        token_budget_penalty=float(rew_cfg.get("token_budget_penalty", -0.5)),
        rag_hallucination_penalty=float(rew_cfg.get("rag_hallucination_penalty", -2.0)),
        token_budget_limit=int(data_cfg.get("token_budget_limit", 2048)),
        contrastive_fix_bonus=float(rew_cfg.get("contrastive_fix_bonus", 0.5)),
        contrastive_regression_penalty=float(rew_cfg.get("contrastive_regression_penalty", -0.5)),
        repetition_penalty_weight=float(rew_cfg.get("repetition_penalty_weight", 0.2)),
    )
    use_gemma4_native = bool(data_cfg.get("use_gemma4_native", True))
    use_contrastive_pass2 = bool(grpo_cfg.get("contrastive_pass2", True))

    using_peft = hasattr(policy_model.base_model, "disable_adapter")
    if not using_peft:
        if bool(cfg["model"].get("train_core_only", True)):
            policy_model.configure_trainable_parameters("stage3_rft_core")
        else:
            policy_model.configure_trainable_parameters("all")

    if ref_model is not None:
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

    if bool(tr_cfg.get("gradient_checkpointing", False)):
        if hasattr(policy_model.base_model, "gradient_checkpointing_enable"):
            policy_model.base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(policy_model.base_model, "enable_input_require_grads"):
                policy_model.base_model.enable_input_require_grads()

    base_lr = float(tr_cfg.get("learning_rate", 2e-6))
    gate_lr = float(tr_cfg.get("loop_gate_lr", 1.0e-3))
    gate_param_ids = {id(policy_model.loop_alpha)} | {
        id(p) for p in policy_model.loop_transition_norm.parameters()
    }
    backbone_params = [p for p in policy_model.parameters() if p.requires_grad and id(p) not in gate_param_ids]
    gate_params = [p for p in policy_model.parameters() if p.requires_grad and id(p) in gate_param_ids]
    trainable = backbone_params + gate_params
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": base_lr, "weight_decay": 0.01})
    if gate_params:
        param_groups.append({"params": gate_params, "lr": gate_lr, "weight_decay": 0.0})

    optim_name = str(tr_cfg.get("optim", "adamw"))
    if optim_name == "paged_adamw_8bit":
        try:
            import bitsandbytes as bnb

            optimizer: torch.optim.Optimizer = bnb.optim.PagedAdamW8bit(param_groups)
        except Exception:
            optimizer = torch.optim.AdamW(param_groups)
    else:
        optimizer = torch.optim.AdamW(param_groups)
    logger.info(
        "Stage 3 GRPO optimizer param_groups: backbone=%d (lr=%.2e, wd=0.01), loop_gate=%d (lr=%.2e, wd=0.0)",
        len(backbone_params),
        base_lr,
        len(gate_params),
        gate_lr,
    )
    device = next(policy_model.parameters()).device

    num_gens = int(grpo_cfg.get("num_generations", 6))
    clip_eps = float(grpo_cfg.get("clip_eps", 0.2))
    clip_eps_low = float(grpo_cfg.get("clip_eps_low", clip_eps))
    clip_eps_high = float(grpo_cfg.get("clip_eps_high", clip_eps))
    use_adv_invalid_penalty = bool(grpo_cfg.get("advantage_invalid_format_penalty", True))
    w_invalid_cfg = grpo_cfg.get("invalid_format_w_invalid", None)
    kl_beta = float(grpo_cfg.get("beta", 0.04))
    max_new_tokens = int(data_cfg.get("max_completion_length", 2048))
    max_steps = int(tr_cfg.get("max_steps", 0))
    logging_steps = int(tr_cfg.get("logging_steps", 2))
    save_steps = int(tr_cfg.get("save_steps", 200))
    output_dir = Path(tr_cfg["output_dir"])
    final_model_dir = Path(tr_cfg["final_model_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    prompts_scanned = 0
    skipped_zero_var = 0
    max_prompts_scan = max_steps * 4 if max_steps > 0 else len(prompts_data)
    reward_means: list[float] = []
    answer_hits: list[float] = []
    t_log = time.perf_counter()
    init_ref_alpha = float(policy_model.loop_alpha.detach().cpu().item())

    for item in prompts_data:
        if max_steps > 0 and global_step >= max_steps:
            break
        if prompts_scanned >= max_prompts_scan:
            logger.warning("Reached max_prompts_scan=%d at global_step=%d; stopping.", max_prompts_scan, global_step)
            break
        prompts_scanned += 1
        prompt_text = str(item["prompt"])
        rag_ctx = str(item.get("rag_context", "")).strip()
        formatted_prompt, output_mode, req_json = build_grpo_prompt(
            item,
            use_gemma4_native=use_gemma4_native,
        )

        pass1_baseline: str | None = None
        if use_contrastive_pass2:
            if "pass1_baseline" in item and item["pass1_baseline"] is not None:
                pass1_baseline = str(item["pass1_baseline"])
            else:
                pass1_baseline = sample_pass1_baseline(
                    policy_model,
                    tokenizer,
                    formatted_prompt,
                    max_new_tokens=max_new_tokens,
                )

        rollouts = sample_rollouts_2pass(
            policy_model,
            tokenizer,
            formatted_prompt,
            num_generations=num_gens,
            max_new_tokens=max_new_tokens,
            temperature=float(grpo_cfg.get("temperature", 0.8)),
            top_p=float(grpo_cfg.get("top_p", 0.95)),
        )

        breakdowns = [
            reward_engine.score_completion(
                r["completion_text"],
                ground_truth=str(item.get("ground_truth", "")),
                prompt=prompt_text,
                subject=str(item.get("subject", "toan")),
                rag_context=rag_ctx,
                output_mode=output_mode,
                require_json_rubric=req_json,
                token_count=r["completion_tokens"],
                pass1_baseline=pass1_baseline,
                ifeval_constraints=item.get("ifeval_constraints"),
            )
            for r in rollouts
        ]
        raw_rewards = [b.total_reward for b in breakdowns]
        invalid_mask = torch.tensor(
            [bool(b.invalid_internal_format) for b in breakdowns],
            dtype=torch.bool,
            device=device,
        )
        has_invalid_fmt = bool(use_adv_invalid_penalty and invalid_mask.any().item())
        hit_rate = sum(1 for b in breakdowns if b.answer_reward > 0) / max(1, len(breakdowns))
        reward_tensor = torch.tensor(raw_rewards, dtype=torch.float32, device=device)
        mean_r = float(reward_tensor.mean().cpu().item())
        reward_std = float(reward_tensor.std(unbiased=False).cpu().item())
        reward_means.append(mean_r)
        answer_hits.append(hit_rate)

        if reward_std < 1e-5 and not has_invalid_fmt:
            skipped_zero_var += 1
            if skipped_zero_var <= 10 or skipped_zero_var % 10 == 0:
                logger.info(
                    "skip zero-var prompt=%d (step=%d/%d) rewards=%s hit=%.2f",
                    prompts_scanned,
                    global_step,
                    max_steps if max_steps > 0 else len(prompts_data),
                    [round(x, 2) for x in raw_rewards],
                    hit_rate,
                )
            continue

        if reward_std < 1e-5:
            advantages = torch.zeros_like(reward_tensor)
        else:
            advantages = compute_grpo_advantages(reward_tensor).squeeze(0)

        if has_invalid_fmt:
            advantages = apply_invalid_format_advantage_penalty(
                advantages,
                invalid_mask,
                w_invalid=float(w_invalid_cfg) if w_invalid_cfg is not None else None,
                group_size=len(rollouts),
            )

        # Memory-safe per-rollout gradient accumulation (identical math to full-group backward, 1/G peak VRAM)
        optimizer.zero_grad(set_to_none=True)
        step_loss_accum = 0.0
        step_kl_accum = 0.0
        n_rollouts = max(1, len(rollouts))

        for r_idx, r in enumerate(rollouts):
            ids = r["full_ids"].unsqueeze(0).to(device)
            lbl = r["labels"].unsqueeze(0).to(device)

            with torch.no_grad():
                if ref_model is not None:
                    ref_out = ref_model(input_ids=ids, use_cache=False, num_loops=2)
                elif using_peft:
                    saved_alpha = policy_model.loop_alpha.detach().clone()
                    policy_model.loop_alpha.data.fill_(init_ref_alpha)
                    policy_model.eval()
                    try:
                        with policy_model.base_model.disable_adapter():
                            ref_out = policy_model(input_ids=ids, use_cache=False, num_loops=2)
                    finally:
                        policy_model.loop_alpha.data.copy_(saved_alpha)
                else:
                    policy_model.eval()
                    ref_out = policy_model(input_ids=ids, use_cache=False, num_loops=2)
                ref_lp = compute_sequence_logps(ref_out.logits, lbl).squeeze(0)
                del ref_out

            policy_model.train()
            pol_out = policy_model(input_ids=ids, use_cache=False, num_loops=2)
            pol_lp = compute_sequence_logps(pol_out.logits, lbl).squeeze(0)
            old_lp = pol_lp.detach()
            del pol_out

            loss_i, m_i = compute_grpo_policy_loss(
                policy_logps=pol_lp.unsqueeze(0),
                old_logps=old_lp.unsqueeze(0),
                ref_logps=ref_lp.unsqueeze(0),
                advantages=advantages[r_idx : r_idx + 1],
                clip_eps=clip_eps,
                clip_eps_low=clip_eps_low,
                clip_eps_high=clip_eps_high,
                kl_beta=kl_beta,
            )
            (loss_i / float(n_rollouts)).backward()
            step_loss_accum += m_i["grpo_total_loss"] / float(n_rollouts)
            step_kl_accum += m_i["kl_div"] / float(n_rollouts)

        torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(tr_cfg.get("max_grad_norm", 0.5)))
        optimizer.step()
        global_step += 1

        if logging_steps > 0 and (global_step == 1 or global_step % logging_steps == 0):
            dt = time.perf_counter() - t_log
            t_log = time.perf_counter()
            vram_gb = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
            logger.info(
                "step=%d/%d scanned=%d skip0=%d reward=%.4f hit=%.2f loss=%.4f kl=%.4f alpha=%.5f vram_gb=%.2f sec=%.1f",
                global_step,
                max_steps if max_steps > 0 else len(prompts_data),
                prompts_scanned,
                skipped_zero_var,
                mean_r,
                hit_rate,
                step_loss_accum,
                step_kl_accum,
                float(policy_model.loop_alpha.detach().cpu().item()),
                vram_gb,
                dt,
            )

        if save_steps > 0 and global_step % save_steps == 0:
            ckpt_dir = output_dir / f"checkpoint-{global_step}"
            policy_model.save_vme_checkpoint(ckpt_dir)
            if sync_manager is not None:
                sync_manager.sync_checkpoint(ckpt_dir, parent_output_dir=output_dir)

    if using_peft and hasattr(policy_model.base_model, "merge_and_unload"):
        policy_model.base_model = policy_model.base_model.merge_and_unload()
    policy_model.save_vme_checkpoint(final_model_dir)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(final_model_dir)
    init_dir = Path(cfg["model"]["init_checkpoint"])
    if init_dir.is_dir():
        for fname in (
            "preprocessor_config.json",
            "processor_config.json",
            "image_processor_config.json",
            "chat_template.jinja",
            "chat_template.json",
        ):
            src = init_dir / fname
            dst = final_model_dir / fname
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
    if sync_manager is not None:
        sync_manager.sync_checkpoint(final_model_dir)

    return {
        "stage": 3,
        "global_steps_completed": global_step,
        "prompts_scanned": prompts_scanned,
        "skipped_zero_var": skipped_zero_var,
        "mean_group_reward": round(sum(reward_means) / len(reward_means), 4) if reward_means else 0.0,
        "mean_answer_hit_rate": round(sum(answer_hits) / len(answer_hits), 4) if answer_hits else 0.0,
        "final_alpha": round(float(policy_model.loop_alpha.detach().cpu().item()), 6),
        "final_model_dir": str(final_model_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3 RFT / GRPO Training for VME-1.0.")
    parser.add_argument("--config", default="configs/stage3_rft_grpo.yaml")
    parser.add_argument("--gate-report", default="", help="Path to Stage-Gate 2 JSON report.")
    parser.add_argument("--skip-gate-check", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    configure_blackwell_runtime()
    gate_cfg = cfg.get("stage_gate", {})
    enforce_previous_stage_gate(
        args.gate_report,
        expected_previous_stage=int(gate_cfg.get("previous_stage", 2)),
        allow_skip=args.skip_gate_check or not bool(gate_cfg.get("require_previous_gate_pass", True)),
    )

    prompts_data: list[dict[str, Any]] = []
    with Path(cfg["data"]["train_file"]).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                prompts_data.append(json.loads(line))

    colab_cfg = cfg.get("colab_persistence", {})
    keepalive = ColabKeepAliveAndTunnel()
    if bool(colab_cfg.get("enable_keepalive", True)):
        keepalive.start_heartbeat()

    try:
        from transformers import AutoTokenizer

        init_ckpt = cfg["model"]["init_checkpoint"]
        tokenizer = AutoTokenizer.from_pretrained(init_ckpt)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if bool(cfg.get("data", {}).get("use_gemma4_native", True)):
            apply_vme11_chat_template(tokenizer)

        dtype = torch.bfloat16 if cfg["training"].get("bf16", True) else torch.float32
        device_map = "cuda:0" if torch.cuda.is_available() else None
        policy_model = VME1LoopForConditionalGeneration.from_vme_checkpoint(
            init_ckpt, torch_dtype=dtype, device_map=device_map
        )
        if bool(cfg["model"].get("use_lora_for_ref_free_kl", True)):
            from peft import LoraConfig, TaskType, get_peft_model

            core_only = bool(cfg["model"].get("train_core_only", True))
            target_modules: Any = (
                r".*language_model\.layers\.(1[2-9]|2[0-9]|3[0-5])\..*"
                r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
                if core_only
                else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            )
            peft_cfg = LoraConfig(
                r=int(cfg["model"].get("lora_r", 64)),
                lora_alpha=int(cfg["model"].get("lora_alpha", 128)),
                lora_dropout=0.05,
                bias="none",
                target_modules=target_modules,
                task_type=TaskType.CAUSAL_LM,
            )
            policy_model.base_model = get_peft_model(policy_model.base_model, peft_cfg)
            policy_model.loop_alpha.requires_grad = True
            for p in policy_model.loop_transition_norm.parameters():
                p.requires_grad = True
            ref_model = None
        else:
            ref_model = copy.deepcopy(policy_model)
        sync_mgr = ColabCheckpointSyncManager(ColabPersistenceConfig.from_yaml_section(colab_cfg))
        summary = run_grpo_training(
            policy_model, ref_model, tokenizer, prompts_data, cfg, sync_manager=sync_mgr
        )
        print(json.dumps(summary, indent=2))
    finally:
        keepalive.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
