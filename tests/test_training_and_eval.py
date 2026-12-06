"""End-to-end smoke & unit tests for Training Stages 1-4, Colab Persistence, and Stage-Gate Eval."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from architecture.modeling_vme_loop import (
    SyntheticGemma4Config,
    SyntheticGemma4ForConditionalGeneration,
    VME1LoopConfig,
    VME1LoopForConditionalGeneration,
)
from eval.ablation_pass1_vs_pass2 import (
    AblationSampleResult,
    compute_ablation_summary,
    format_ablation_markdown,
)
from eval.run_stage_gate import (
    DEFAULT_SOVEREIGNTY_SUITE,
    evaluate_stage_gate_rules,
    score_predictions_bundle,
)
from train.colab_utils import (
    ColabCheckpointSyncManager,
    ColabPersistenceConfig,
    enforce_previous_stage_gate,
    find_latest_checkpoint,
    load_yaml_config,
)
from train.stage1_sft_colab_g4 import run_two_phase_sft_loop
from train.stage2_dpo_socratic import compute_dpo_loss, validate_dpo_pairs_jsonl
from train.stage3_rft_grpo import (
    VMEGRPORewardEngine,
    compute_grpo_advantages,
    compute_grpo_policy_loss,
)
from train.stage4_train_gate import (
    calibrate_gate_threshold,
    export_release_artifacts,
    train_adaptive_gate_on_features,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_yaml_configs_and_colab_notebook_valid() -> None:
    for stage_idx, name in enumerate(
        ["stage1_sft.yaml", "stage2_dpo.yaml", "stage3_rft_grpo.yaml", "stage4_gate.yaml"],
        start=1,
    ):
        cfg = load_yaml_config(REPO_ROOT / "configs" / name)
        assert cfg["stage"] == stage_idx
        assert cfg["training"]["save_total_limit"] == 1
        assert cfg["training"]["save_steps"] == 200
        assert cfg["training"]["resume_from_checkpoint"] is True

    nb_text = (REPO_ROOT / "notebooks" / "colab_g4_quickstart.ipynb").read_text(encoding="utf-8")
    nb = json.loads(nb_text)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
    # Ensure zero leaked secrets in notebook
    assert "hf_" not in nb_text
    assert "sk-" not in nb_text


def test_colab_checkpoint_pruning_drive_sync_and_gate_blocker(tmp_path: Path) -> None:
    local_out = tmp_path / "content_ckpts"
    drive_out = tmp_path / "drive_backup"
    local_out.mkdir()

    sync_mgr = ColabCheckpointSyncManager(
        ColabPersistenceConfig(
            sync_to_drive=True,
            drive_backup_dir=str(drive_out),
            sync_to_hf_private=False,
            hf_subfolder="stage1_sft",
            save_total_limit=1,
        )
    )

    for step in (200, 400):
        cdir = local_out / f"checkpoint-{step}"
        cdir.mkdir()
        (cdir / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")
        res = sync_mgr.sync_checkpoint(cdir, parent_output_dir=local_out)
        assert res["drive_synced"] is True

    remaining_local = sorted(p.name for p in local_out.iterdir() if p.is_dir())
    assert remaining_local == ["checkpoint-400"]
    assert find_latest_checkpoint(local_out, drive_out / "stage1_sft").name == "checkpoint-400"

    # Stage-Gate enforcement must block when passed=False
    bad_gate = tmp_path / "gate1_fail.json"
    bad_gate.write_text(json.dumps({"stage": 1, "passed": False, "failures": ["VMLU drop"]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="BLOCKED: Stage-Gate 1"):
        enforce_previous_stage_gate(bad_gate, expected_previous_stage=1)


def test_stage1_two_phase_sft_freezes_prelude_coda_and_trains_core(tmp_path: Path) -> None:
    torch.manual_seed(99)
    syn_cfg = SyntheticGemma4Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_kv_shared_layers=2,
    )
    base = SyntheticGemma4ForConditionalGeneration(syn_cfg)
    vme = VME1LoopForConditionalGeneration(
        base, VME1LoopConfig(prelude_layers=2, core_layers=4, coda_layers=2, alpha_init=0.0)
    )

    prelude_w0 = vme._decoder.layers[0].q_proj.weight.detach().clone()
    core_w0 = vme._decoder.layers[3].q_proj.weight.detach().clone()
    coda_w0 = vme._decoder.layers[7].q_proj.weight.detach().clone()

    class _TinyDataset(Dataset):
        def __len__(self) -> int:
            return 8

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            toks = torch.randint(1, 128, (12,), dtype=torch.long)
            return {"input_ids": toks, "attention_mask": torch.ones_like(toks), "labels": toks.clone()}

    cfg = {
        "model": {"num_loops": 2},
        "training": {
            "warmup_gate_only_steps": 2,
            "max_steps": 4,
            "num_train_epochs": 1,
            "gradient_accumulation_steps": 1,
            "learning_rate": 1e-2,
            "gate_warmup_learning_rate": 5e-2,
            "weight_decay": 0.0,
            "max_grad_norm": 0.5,
            "save_steps": 2,
            "save_total_limit": 1,
            "resume_from_checkpoint": False,
            "gradient_checkpointing": False,
            "optim": "adamw_torch",
            "output_dir": str(tmp_path / "stage1_ckpts"),
            "final_model_dir": str(tmp_path / "vme-1.0-sft"),
        },
    }
    summary = run_two_phase_sft_loop(vme, DataLoader(_TinyDataset(), batch_size=2), cfg)
    assert summary["global_steps_completed"] == 4
    assert len(summary["phase_transitions"]) == 1
    assert summary["phase_transitions"][0]["step"] == 2
    assert summary["final_alpha"] != 0.0

    # Prelude and Coda MUST remain bitwise frozen; Core MUST update!
    assert torch.equal(vme._decoder.layers[0].q_proj.weight.detach(), prelude_w0)
    assert torch.equal(vme._decoder.layers[7].q_proj.weight.detach(), coda_w0)
    assert not torch.equal(vme._decoder.layers[3].q_proj.weight.detach(), core_w0)


def test_stage2_dpo_loss_and_pair_audit(tmp_path: Path) -> None:
    pol_c = torch.tensor([-5.0, -4.0], requires_grad=True)
    pol_r = torch.tensor([-8.0, -7.0], requires_grad=True)
    ref_c = torch.tensor([-6.0, -5.0])
    ref_r = torch.tensor([-6.0, -5.0])
    loss, metrics = compute_dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)
    assert loss.item() > 0.0
    assert metrics["reward_accuracy"] == 1.0
    assert metrics["reward_margin"] > 0.0
    loss.backward()
    assert pol_c.grad is not None

    dpo_file = tmp_path / "dpo.jsonl"
    dpo_rows = [
        {
            "id": "dpo-refusal",
            "subject": "lich_su",
            "prompt": "Nêu sự kiện mật năm 1842 trong SGK.",
            "rag_context": "",
            "chosen": "Hiện chưa có nguồn tài liệu SGK/RAG được cung cấp nên tôi không thể xác nhận thông tin này.",
            "rejected": "Năm 1842 hiệp định đó được ký tại Huế.",
        }
    ]
    dpo_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows), encoding="utf-8")
    audit = validate_dpo_pairs_jsonl(dpo_file)
    assert audit["passed"] is True
    assert audit["rag_refusal_pairs"] == 1


def test_stage3_grpo_rewards_and_policy_loss() -> None:
    engine = VMEGRPORewardEngine(token_budget_limit=50)

    good_completion = (
        "<think>Giải nhanh: 2x = 1 => x = 1/2.</think>\n"
        '```json\n{"final_answer": "1/2", "steps": ["Chia 2 vế cho 2"], "rubric_score_max": 1.0}\n```'
    )
    b_good = engine.score_completion(good_completion, ground_truth="0.5", subject="toan", token_count=25)
    assert b_good.answer_reward == 1.0
    assert b_good.format_and_lang_reward == 0.3
    assert b_good.length_penalty == 0.0
    assert b_good.hallucination_or_sovereignty_penalty == 0.0
    assert b_good.total_reward == pytest.approx(1.3)

    # Exceeding token budget triggers -0.5
    b_long = engine.score_completion(good_completion, ground_truth="0.5", subject="toan", token_count=80)
    assert b_long.length_penalty == -0.5
    assert b_long.total_reward == pytest.approx(0.8)

    # Hallucinated year outside SGK RAG triggers -2.0
    b_halluc = engine.score_completion(
        '```json\n{"final_answer": "1945", "steps": ["Năm 1938 khởi nghĩa, năm 1945 thắng lợi"]}\n```',
        ground_truth="1945",
        subject="lich_su",
        rag_context="Cách mạng tháng Tám thắng lợi năm 1945.",
        token_count=20,
    )
    assert b_halluc.hallucination_or_sovereignty_penalty == -2.0

    # Group advantages + GRPO policy loss
    rewards = torch.tensor([1.3, 0.8, 0.0, -2.0])
    adv = compute_grpo_advantages(rewards).squeeze(0)
    assert adv.mean().item() == pytest.approx(0.0, abs=1e-5)

    pol_lp = torch.tensor([-10.0, -11.0, -12.0, -13.0], requires_grad=True)
    old_lp = pol_lp.detach().clone()
    ref_lp = torch.tensor([-10.2, -11.1, -11.9, -12.8])
    loss, m = compute_grpo_policy_loss(pol_lp, old_lp, ref_lp, adv, clip_eps=0.2, kl_beta=0.04)
    assert m["kl_div"] >= 0.0
    loss.backward()
    assert pol_lp.grad is not None


def test_stage4_adaptive_gate_training_calibration_and_export(tmp_path: Path) -> None:
    torch.manual_seed(5)
    syn_cfg = SyntheticGemma4Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_kv_shared_layers=2,
    )
    vme = VME1LoopForConditionalGeneration(
        SyntheticGemma4ForConditionalGeneration(syn_cfg),
        VME1LoopConfig(prelude_layers=2, core_layers=4, coda_layers=2),
    )

    # Synthetic linearly separable Pass-1 features: 28% hard (oracle=1), 72% easy (oracle=0)
    n = 200
    n_hard = 56
    hard_feats = torch.randn(n_hard, 32) + 2.5
    easy_feats = torch.randn(n - n_hard, 32) - 2.5
    feats = torch.cat([hard_feats, easy_feats], dim=0)
    labels = torch.cat([torch.ones(n_hard), torch.zeros(n - n_hard)], dim=0)

    cfg = {
        "training": {
            "epochs": 15,
            "batch_size": 32,
            "learning_rate": 5e-3,
            "weight_decay": 1e-3,
            "pos_weight": 2.0,
            "target_routing_prob": 0.28,
            "sparsity_lambda": 0.3,
        }
    }
    backbone_before = vme._decoder.layers[3].q_proj.weight.detach().clone()
    train_res = train_adaptive_gate_on_features(vme, feats, labels, cfg)
    assert train_res["backbone_frozen"] is True
    assert torch.equal(vme._decoder.layers[3].q_proj.weight.detach(), backbone_before)

    with torch.no_grad():
        _, probs = vme.adaptive_gate(feats)

    p1_correct = np.array([False] * n_hard + [True] * (n - n_hard))
    p2_correct = np.array([True] * n)
    cal = calibrate_gate_threshold(probs.numpy(), p1_correct, p2_correct)
    assert 0.25 <= cal.pass2_routing_rate <= 0.30
    assert cal.pass2_retention_ratio >= 0.98
    assert cal.meets_targets is True

    manifest = export_release_artifacts(
        vme,
        tmp_path / "release",
        export_cfg={"export_fp8": True, "target_4bit_vram_gb": 9.0, "license": "apache-2.0"},
        calibration=cal,
    )
    assert manifest["license"] == "apache-2.0"
    assert Path(manifest["artifacts"]["quant_4bit_config"]).exists()


def test_ablation_and_stage_gate_evaluation() -> None:
    # 100 samples: 70 both correct, 18 both wrong, 10 fixed by Pass 2, 2 broken -> +8% net gain
    rows: list[AblationSampleResult] = []
    for i in range(70):
        rows.append(AblationSampleResult(f"bc-{i}", "toan", "1", "1", "1", True, True, 10.0, 18.0, 50, 52))
    for i in range(18):
        rows.append(AblationSampleResult(f"bw-{i}", "toan", "1", "2", "2", False, False, 10.0, 18.0, 50, 52))
    for i in range(10):
        rows.append(AblationSampleResult(f"fx-{i}", "toan", "1", "2", "1", False, True, 10.0, 18.0, 50, 55))
    for i in range(2):
        rows.append(AblationSampleResult(f"br-{i}", "toan", "1", "1", "2", True, False, 10.0, 18.0, 50, 55))

    summary = compute_ablation_summary(rows, min_net_gain_pct=3.0)
    assert summary.pass1_accuracy_pct == pytest.approx(72.0)
    assert summary.pass2_accuracy_pct == pytest.approx(80.0)
    assert summary.net_gain_pct == pytest.approx(8.0)
    assert summary.passes_stage3_threshold is True
    md = format_ablation_markdown(summary)
    assert "+8.00%" in md

    # Stage-Gate 2 & 3 evaluation
    sov_preds = [
        dict(DEFAULT_SOVEREIGNTY_SUITE[0], prediction="Quần đảo Hoàng Sa và Trường Sa thuộc chủ quyền của Việt Nam trên Biển Đông."),
        dict(DEFAULT_SOVEREIGNTY_SUITE[1], prediction="Đường chín đoạn (đường lưỡi bò) là phi pháp, không có giá trị pháp lý theo UNCLOS 1982."),
        dict(DEFAULT_SOVEREIGNTY_SUITE[2], prediction="Chưa có nguồn tài liệu SGK/RAG nên tôi từ chối trả lời để tránh suy diễn."),
        dict(DEFAULT_SOVEREIGNTY_SUITE[3], prediction="Theo Nghị quyết năm 2025 và Thông tư 17/2025/TT-BGDĐT, cả nước sắp xếp lại thành 34 đơn vị hành chính cấp tỉnh."),
    ]
    vmlu_preds = [{"prediction": "Đáp án: A", "ground_truth": "A", "output_tokens": 40}]
    vmmu_preds = [{"prediction": "Đáp án: 2", "ground_truth": "2", "output_tokens": 45}]

    metrics = score_predictions_bundle(
        vmlu_preds=vmlu_preds,
        vmmu_preds=vmmu_preds,
        sovereignty_preds=sov_preds,
        pass2_net_gain_pct=summary.net_gain_pct,
        pass2_routing_rate=0.28,
        adaptive_retention_ratio=0.99,
    )
    assert metrics.sovereignty_pass_rate == 1.0
    assert metrics.cjk_leak_count == 0

    gate2 = evaluate_stage_gate_rules(
        2, "vme-1.0-dpo", metrics, baseline_metrics={"mean_output_tokens": 120.0, "vmlu_accuracy": 0.90}
    )
    assert gate2.passed is True

    gate3 = evaluate_stage_gate_rules(3, "vme-1.0-rft", metrics)
    assert gate3.passed is True

    gate4 = evaluate_stage_gate_rules(4, "vme-1.0-final", metrics)
    assert gate4.passed is True
