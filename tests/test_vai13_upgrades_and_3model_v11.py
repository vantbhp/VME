"""Unit tests for VAI-1.3 P0 Trainer Upgrades, IFEval-VN, Identity Hygiene, and 3-Model Benchmark Configs."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml

from scripts.audit_and_hygiene_vme11 import _SELF_ID_LEAK_RE
from train.stage1_sft_colab_g4 import compute_sample_normalized_sft_loss
from train.stage3_rft_grpo import (
    VMEGRPORewardEngine,
    apply_invalid_format_advantage_penalty,
    compute_5gram_repetition_penalty,
    compute_grpo_advantages,
    compute_grpo_policy_loss,
    detect_invalid_internal_format,
    verify_ifeval_constraints,
)


def test_sample_normalized_sft_loss_equal_weight_short_vs_long() -> None:
    """VAI-1.3 Eq. 11: a 2-token sample and a 10-token sample must carry equal weight (0.5 each)."""
    vocab = 8
    logits = torch.zeros(2, 12, vocab)
    # Sample 0: 2 supervised tokens with high loss (target=1, logit[0]=4.0)
    logits[0, :, 0] = 4.0
    # Sample 1: 10 supervised tokens with low loss (target=0, logit[0]=4.0)
    logits[1, :, 0] = 4.0

    labels = torch.full((2, 12), -100, dtype=torch.long)
    labels[0, 1:3] = 1
    labels[1, 1:11] = 0

    sn_loss = compute_sample_normalized_sft_loss(logits, labels)
    # Manual per-sample CE
    p_hi = torch.nn.functional.cross_entropy(logits[0, 0:2], torch.ones(2, dtype=torch.long))
    p_lo = torch.nn.functional.cross_entropy(logits[1, 0:10], torch.zeros(10, dtype=torch.long))
    expected = 0.5 * (p_hi + p_lo)
    assert math.isclose(float(sn_loss.item()), float(expected.item()), rel_tol=1e-5)

    # Verify it strictly differs from token-averaged loss (which weights sample 1 by 10/12)
    token_avg = (2.0 * p_hi + 10.0 * p_lo) / 12.0
    assert float(sn_loss.item()) > float(token_avg.item()) + 1.0


def test_5gram_repetition_penalty_clean_vs_looping() -> None:
    clean = (
        "Để giải phương trình bậc hai ta tính biệt thức delta rồi xét dấu từng trường hợp "
        "và kết luận nghiệm cuối cùng một cách chính xác."
    )
    assert compute_5gram_repetition_penalty(clean) == 0.0

    looping = " ".join(["ta suy ra giá trị bằng"] * 12)
    pen = compute_5gram_repetition_penalty(looping)
    assert -1.0 <= pen < -0.5


def test_advantage_level_invalid_format_penalty_survives_zero_var_group() -> None:
    """VAI-1.3 Eq. 15 & Appendix C: even if all G rollouts fail format (zero variance), penalty stays negative."""
    adv = torch.zeros(6)
    all_invalid = torch.ones(6, dtype=torch.bool)
    penalized = apply_invalid_format_advantage_penalty(adv, all_invalid, w_invalid=-2.0, group_size=6)
    assert torch.allclose(penalized, torch.full((6,), -2.0))

    # Mixed group: valid trajectories keep positive advantage, invalid forced <= w_invalid
    base_adv = compute_grpo_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0])).squeeze(0)
    mask = torch.tensor([True, False, False, True])
    out = apply_invalid_format_advantage_penalty(base_adv, mask, w_invalid=-1.5, group_size=4)
    assert float(out[0].item()) <= -1.5  # previously +1.0, now forced <= -1.5
    assert float(out[1].item()) == pytest.approx(float(base_adv[1].item()))
    assert float(out[3].item()) <= -1.5


def test_detect_invalid_internal_format() -> None:
    ok_tutor = "<think>\nPhân tích bài toán.\n</think>\nLời giải hoàn chỉnh.\nĐáp án: 42"
    bad, reasons = detect_invalid_internal_format(ok_tutor, output_mode="tutor")
    assert not bad and reasons == []

    unclosed = "<think>\nQuên đóng thẻ suy luận\nĐáp án: 42"
    bad2, r2 = detect_invalid_internal_format(unclosed, output_mode="tutor")
    assert bad2 and "unmatched_think_tag" in r2

    cjk_resp = "<think>\nOk\n</think>\nLời giải với chữ 中文 bị rò."
    bad3, r3 = detect_invalid_internal_format(cjk_resp, output_mode="tutor")
    assert bad3 and "cjk_leakage" in r3


def test_asymmetric_clip_higher_policy_loss() -> None:
    # Ratio = exp(0.24) ~= 1.271 (inside [0.8, 1.28] Clip-Higher, outside symmetric [0.8, 1.2])
    old_lp = torch.tensor([-10.0])
    pol_lp = torch.tensor([-9.76])
    ref_lp = torch.tensor([-10.0])
    adv = torch.tensor([1.0])

    loss_sym, _ = compute_grpo_policy_loss(pol_lp, old_lp, ref_lp, adv, clip_eps=0.2, kl_beta=0.0)
    loss_hi, _ = compute_grpo_policy_loss(
        pol_lp, old_lp, ref_lp, adv, clip_eps_low=0.2, clip_eps_high=0.28, kl_beta=0.0
    )
    # Symmetric clips at 1.20 -> pg_loss = -1.20; Clip-Higher allows ~1.271 -> pg_loss ~= -1.271
    assert float(loss_sym.item()) == pytest.approx(-1.20, abs=1e-4)
    assert float(loss_hi.item()) < float(loss_sym.item()) - 0.05


def test_ifeval_vn_verifier_and_reward_engine() -> None:
    constraints = {
        "exact_bullets": 3,
        "max_words": 60,
        "required_keywords": ["GDPT 2018"],
        "forbidden_keywords": ["tuyệt đối hoàn hảo"],
    }
    good = (
        "<think>\nKiểm tra 3 gạch đầu dòng.\n</think>\n"
        "- Định lý Pythagoras áp dụng cho tam giác vuông.\n"
        "- Kiến thức cốt lõi trong GDPT 2018.\n"
        "- Nhớ kiểm tra cạnh huyền lớn nhất."
    )
    ok, ratio, failed = verify_ifeval_constraints(good, constraints)
    assert ok and ratio == 1.0 and failed == []

    engine = VMEGRPORewardEngine()
    rb = engine.score_completion(good, ground_truth="", output_mode="tutor", ifeval_constraints=constraints)
    assert rb.answer_reward == pytest.approx(1.0)
    assert rb.repetition_penalty == 0.0
    assert rb.invalid_internal_format is False


def test_self_identity_leak_regex() -> None:
    assert _SELF_ID_LEAK_RE.search("Xin chào, tôi là ChatGPT được phát triển bởi OpenAI.") is not None
    assert _SELF_ID_LEAK_RE.search("Mình là một mô hình AI của Anthropic.") is not None
    clean_vme = (
        "Không phải đâu bạn nhé! Mình là VME (Vietnamese Multimodal Education) — trợ lý gia sư AI mã nguồn mở "
        "do cộng đồng nghiên cứu độc lập vantbhp xây dựng."
    )
    assert _SELF_ID_LEAK_RE.search(clean_vme) is None


def test_3model_fair_benchmark_configs_valid_and_aligned() -> None:
    root = Path(__file__).resolve().parents[1]
    master = yaml.safe_load((root / "configs/vme_3model_fair_benchmark.yaml").read_text(encoding="utf-8"))
    ltf = yaml.safe_load((root / "configs/vme_ltf_large_24b_pipeline.yaml").read_text(encoding="utf-8"))
    a3b = yaml.safe_load((root / "configs/vme_a3b_large_30b_pipeline.yaml").read_text(encoding="utf-8"))

    assert len(master["contenders"]) == 3
    names = [c["model_name"] for c in master["contenders"]]
    assert names == ["VME-1.1", "VME-LTF-Large-1.0", "VME-A3B-Large-1.0"]
    assert master["shared_datasets"]["sft_train"] == ltf["data"]["sft_train_file"] == a3b["data"]["sft_train_file"]
    assert master["shared_datasets"]["grpo_prompts"] == ltf["data"]["grpo_train_file"] == a3b["data"]["grpo_train_file"]
    assert master["shared_datasets"]["rpo_train"] == ltf["data"]["rpo_train_file"] == a3b["data"]["rpo_train_file"]
    assert ltf["stage1_sft"]["sample_normalized_loss"] is True
    assert a3b["stage1_sft"]["sample_normalized_loss"] is True
    assert ltf["stage2_grpo"]["clip_eps_high"] == 0.28
    assert a3b["stage2_grpo"]["clip_eps_high"] == 0.28
