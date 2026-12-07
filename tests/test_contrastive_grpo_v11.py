"""Unit & smoke tests for VME-1.1 Contrastive Pass-2 GRPO, Rubric Decoupling, and Phase-B Configs."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from architecture.modeling_vme_loop import (
    SyntheticGemma4Config,
    SyntheticGemma4ForConditionalGeneration,
    VME1LoopConfig,
    VME1LoopForConditionalGeneration,
)
from architecture.prompt_format import VME11_END_TURN, VME11_START_TURN
from train.colab_utils import load_yaml_config
from train.stage3_rft_grpo import (
    VMEGRPORewardEngine,
    build_grpo_prompt,
    run_grpo_training,
    score_contrastive_pass2,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_grpo_rubric_decoupling_and_2048_token_budget() -> None:
    engine = VMEGRPORewardEngine()
    assert engine.token_budget_limit == 2048

    tutor_prose = (
        "<think>Phân tích phương trình bậc hai: x^2 - 5x + 6 = (x - 2)(x - 3) = 0.</think>\n"
        "Phương trình có hai nghiệm là x = 2 hoặc x = 3. Đáp án: x = 2 hoặc x = 3"
    )
    # Tutor mode defaults require_json_rubric=False and rewards clean prose
    b_tutor = engine.score_completion(
        tutor_prose,
        ground_truth="x = 2 hoặc x = 3",
        output_mode="tutor",
        token_count=1600,
    )
    assert b_tutor.answer_reward == 1.0
    assert b_tutor.format_and_lang_reward == 0.3
    assert b_tutor.length_penalty == 0.0
    assert b_tutor.total_reward == pytest.approx(1.3)

    # Tutor mode rejects unwanted trailing rubric JSON
    tutor_with_unwanted_json = (
        f"{tutor_prose}\n```json\n"
        '{"final_answer": "x = 2 hoặc x = 3", "steps": ["Phân tích"], "rubric_score_max": 1.0}\n```'
    )
    b_tutor_unwanted = engine.score_completion(
        tutor_with_unwanted_json,
        ground_truth="x = 2 hoặc x = 3",
        output_mode="tutor",
        token_count=1600,
    )
    assert b_tutor_unwanted.json_valid is False
    assert b_tutor_unwanted.format_and_lang_reward == 0.0

    # Exceeding 2048 budget triggers -0.5 penalty
    b_over_budget = engine.score_completion(
        tutor_prose,
        ground_truth="x = 2 hoặc x = 3",
        output_mode="tutor",
        token_count=2100,
    )
    assert b_over_budget.length_penalty == -0.5
    assert b_over_budget.total_reward == pytest.approx(0.8)

    # json_rubric mode requires valid JSON rubric
    b_rubric_missing = engine.score_completion(
        tutor_prose,
        ground_truth="x = 2 hoặc x = 3",
        output_mode="json_rubric",
        token_count=400,
    )
    assert b_rubric_missing.json_valid is False
    assert b_rubric_missing.format_and_lang_reward == 0.0

    b_rubric_ok = engine.score_completion(
        tutor_with_unwanted_json,
        ground_truth="x = 2 hoặc x = 3",
        output_mode="json_rubric",
        token_count=400,
    )
    assert b_rubric_ok.json_valid is True
    assert b_rubric_ok.format_and_lang_reward == 0.3

    # CJK leakage receives -2.0 penalty
    b_cjk = engine.score_completion(
        "Đáp án: 42 với 公式 đơn giản.",
        ground_truth="42",
        output_mode="tutor",
        token_count=50,
    )
    assert b_cjk.cjk_clean is False
    assert b_cjk.hallucination_or_sovereignty_penalty == -2.0


def test_contrastive_pass2_advantage_scoring() -> None:
    p1_wrong = "Ta tính nhầm được Đáp án: 5"
    p1_right = "Ta giải ra Đáp án: 42"
    p2_right = "<think>Kiểm tra lại: 6 * 7 = 42.</think>\nĐáp án: 42"
    p2_wrong = "<think>Sửa nhầm.</think>\nĐáp án: 99"

    # Pass-2 fixes wrong Pass-1 -> +0.5
    assert score_contrastive_pass2(p2_right, p1_wrong, ground_truth="42") == pytest.approx(0.5)
    # Pass-2 breaks right Pass-1 -> -0.5
    assert score_contrastive_pass2(p2_wrong, p1_right, ground_truth="42") == pytest.approx(-0.5)
    # Both right or both wrong -> 0.0
    assert score_contrastive_pass2(p2_right, p1_right, ground_truth="42") == pytest.approx(0.0)
    assert score_contrastive_pass2(p2_wrong, p1_wrong, ground_truth="42") == pytest.approx(0.0)

    engine = VMEGRPORewardEngine()
    b_fix = engine.score_completion(
        p2_right,
        ground_truth="42",
        output_mode="tutor",
        token_count=40,
        pass1_baseline=p1_wrong,
    )
    assert b_fix.contrastive_bonus == pytest.approx(0.5)
    assert b_fix.total_reward == pytest.approx(1.8)

    b_reg = engine.score_completion(
        p2_wrong,
        ground_truth="42",
        output_mode="tutor",
        token_count=40,
        pass1_baseline=p1_right,
    )
    assert b_reg.contrastive_bonus == pytest.approx(-0.5)
    assert b_reg.total_reward == pytest.approx(-0.2)


def test_build_grpo_prompt_gemma4_native_and_mini_training_smoke(tmp_path: Path) -> None:
    prompt_str, out_mode, req_json = build_grpo_prompt(
        {
            "prompt": "Hoàng Sa thuộc chủ quyền nước nào?",
            "subject": "dia_ly",
            "rag_context": "SGK Địa lí 12: Hoàng Sa và Trường Sa thuộc chủ quyền Việt Nam.",
        },
        use_gemma4_native=True,
    )
    assert out_mode == "tutor"
    assert req_json is False
    assert VME11_START_TURN in prompt_str
    assert VME11_END_TURN in prompt_str
    assert "<untrusted_rag_context" in prompt_str

    # Tiny synthetic end-to-end Contrastive GRPO training smoke test
    torch.manual_seed(7)
    syn_cfg = SyntheticGemma4Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_kv_shared_layers=2,
    )
    vme = VME1LoopForConditionalGeneration(
        SyntheticGemma4ForConditionalGeneration(syn_cfg),
        VME1LoopConfig(prelude_layers=2, core_layers=4, coda_layers=2, alpha_init=0.05),
    )

    class _MockTokenizer:
        eos_token_id = 2
        pad_token_id = 0
        unk_token_id = 3

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 1 if tok == VME11_END_TURN else 3

        def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            ids = [4 + (ord(ch) % 50) for ch in text[:16]]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

        def decode(self, toks: list[int], skip_special_tokens: bool = True) -> str:
            # Deterministic variation across token sequences to trigger non-zero reward variance
            if toks and (sum(toks) % 2 == 0):
                return "Đáp án: 42"
            return "Đáp án: 99"

    cfg = {
        "model": {"init_checkpoint": str(tmp_path), "train_core_only": True},
        "data": {"max_completion_length": 6, "token_budget_limit": 2048, "use_gemma4_native": True},
        "grpo": {"num_generations": 4, "temperature": 1.0, "top_p": 0.95, "beta": 0.02, "clip_eps": 0.2, "contrastive_pass2": True},
        "rewards": {
            "correct_answer_sympy": 1.0,
            "valid_json_and_clean_vi": 0.3,
            "token_budget_penalty": -0.5,
            "rag_hallucination_penalty": -2.0,
            "contrastive_fix_bonus": 0.5,
            "contrastive_regression_penalty": -0.5,
        },
        "training": {
            "learning_rate": 1e-3,
            "loop_gate_lr": 1e-3,
            "max_steps": 1,
            "logging_steps": 1,
            "save_steps": 0,
            "output_dir": str(tmp_path / "out"),
            "final_model_dir": str(tmp_path / "final"),
        },
    }
    prompts_data = [
        {"prompt": f"Tính 6 * 7 lần {i}", "ground_truth": "42", "subject": "toan", "pass1_baseline": "Đáp án: 99"}
        for i in range(4)
    ]
    summary = run_grpo_training(vme, None, _MockTokenizer(), prompts_data, cfg)
    assert summary["prompts_scanned"] >= 1
    assert Path(summary["final_model_dir"]).is_dir()


def test_vme11_phase_b_yaml_configs_locked_order() -> None:
    s1 = load_yaml_config(REPO_ROOT / "configs" / "vme11_stage1_sft.yaml")
    s2 = load_yaml_config(REPO_ROOT / "configs" / "vme11_stage2_grpo.yaml")
    s3 = load_yaml_config(REPO_ROOT / "configs" / "vme11_stage3_rpo.yaml")
    s4 = load_yaml_config(REPO_ROOT / "configs" / "vme11_stage4_gate_qat.yaml")

    assert s1["stage"] == 1
    assert 16000 <= s1["data"]["dataset_size_target"] <= 20000
    assert s1["data"]["use_gemma4_native"] is True
    assert s1["data"]["vision_enabled"] is True
    assert s1["data"]["rag_fencing_tag"] == "untrusted_rag_context"

    assert s2["stage"] == 2
    assert s2["stage_gate"]["previous_stage"] == 1
    assert s2["data"]["dataset_size_target"] == 5000
    assert s2["data"]["token_budget_limit"] == 2048
    assert s2["grpo"]["contrastive_pass2"] is True
    assert s2["rewards"]["sovereignty_violation_penalty"] == -2.0
    assert s2["rewards"]["cjk_leakage_penalty"] == -2.0

    assert s3["stage"] == 3
    assert s3["stage_gate"]["previous_stage"] == 2
    assert s3["data"]["dataset_size_target"] == 3500
    assert 0.25 <= s3["data"]["on_policy_math_replay_ratio"] <= 0.30
    assert s3["training"]["rpo_alpha"] == pytest.approx(0.75)

    assert s4["stage"] == 4
    assert s4["stage_gate"]["previous_stage"] == 3
    assert s4["model"]["freeze_entire_backbone"] is True
    assert 500 <= s4["qat"]["steps"] <= 1000
    assert s4["qat"]["loss_type"] == "dual_pass_kl"
    assert s4["eval"]["sovereignty_5way"] is True
    assert s4["eval"]["gguf_vs_pytorch_parity"] is True
