"""Unit & mathematical verification tests for VME-1.0 Looped Multimodal Transformer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from architecture.modeling_vme_loop import (
    LastPassOnlyKVCache,
    SyntheticGemma4Config,
    SyntheticGemma4ForConditionalGeneration,
    VME1LoopConfig,
    VME1LoopForConditionalGeneration,
    inspect_gemma4_config_json,
    inspect_gemma4_layout,
)
from architecture.verify_step0_identity import run_step0_verification


def test_rejects_instruct_base_checkpoint() -> None:
    for bad_id in ["google/gemma-4-12B-it", "google/gemma-4-12b-instruct", "org/model_it"]:
        cfg = VME1LoopConfig(base_model_id=bad_id, forbid_instruct_base=True)
        with pytest.raises(ValueError, match="Forbidden base checkpoint"):
            cfg.validate_base_model_id()

    good_cfg = VME1LoopConfig(base_model_id="google/gemma-4-12B", forbid_instruct_base=True)
    good_cfg.validate_base_model_id()


def test_dynamic_layer_inspection_12_24_12_and_shared_kv_boundary(tmp_path: Path) -> None:
    valid_config = {
        "text_config": {
            "num_hidden_layers": 48,
            "hidden_size": 3840,
            "num_kv_shared_layers": 12,
            "layer_types": [
                ("full_attention" if (i + 1) % 6 == 0 else "sliding_attention")
                + ("_kv_shared" if i >= 36 else "")
                for i in range(48)
            ],
        }
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(valid_config), encoding="utf-8")

    report = inspect_gemma4_config_json(cfg_path, prelude_layers=12, core_layers=24, coda_layers=12)
    assert report.prelude_range == (0, 12)
    assert report.core_range == (12, 36)
    assert report.coda_range == (36, 48)
    assert report.shared_kv_start_idx == 36
    assert report.core_respects_shared_kv_boundary is True

    # Shared KV starting at layer 32 cuts into Core [12, 36) -> must raise ValueError
    invalid_config = {
        "text_config": {
            "num_hidden_layers": 48,
            "num_kv_shared_layers": 16,
        }
    }
    with pytest.raises(ValueError, match="cuts across the Shared KV Cache region"):
        inspect_gemma4_layout(invalid_config, prelude_layers=12, core_layers=24, coda_layers=12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_step0_mathematical_identity_fp32_and_bf16(dtype: torch.dtype) -> None:
    torch.manual_seed(123)
    syn_cfg = SyntheticGemma4Config(
        vocab_size=256,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_kv_shared_layers=12,
    )
    base = SyntheticGemma4ForConditionalGeneration(syn_cfg).to(dtype=dtype)
    input_ids = torch.randint(1, syn_cfg.vocab_size, (2, 12), dtype=torch.long)
    loop_cfg = VME1LoopConfig(
        base_model_id="google/gemma-4-12B",
        prelude_layers=12,
        core_layers=24,
        coda_layers=12,
        alpha_init=0.0,
    )
    report = run_step0_verification(base, input_ids, loop_cfg, mode="synthetic", tolerance=1e-4)
    assert report.passed is True
    assert report.abs_loss_diff == pytest.approx(0.0, abs=1e-4)
    assert report.max_logit_abs_diff == pytest.approx(0.0, abs=1e-4)
    assert report.max_pass2_vs_pass1_hidden_diff == pytest.approx(0.0, abs=1e-4)
    assert report.alpha_step0_grad_norm > 0.0
    assert report.kv_cache_len_pass1 == 12
    assert report.kv_cache_len_pass2 == 12


def test_nonzero_alpha_changes_pass2_and_preserves_kv_cache_length() -> None:
    torch.manual_seed(7)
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
    loop_cfg = VME1LoopConfig(prelude_layers=2, core_layers=4, coda_layers=2, alpha_init=0.75)
    vme = VME1LoopForConditionalGeneration(base, loop_cfg)
    vme.eval()

    x = torch.randint(1, 128, (2, 10))
    with torch.no_grad():
        out1 = vme(input_ids=x, num_loops=1, use_cache=False, return_loop_diagnostics=True)
        out2 = vme(input_ids=x, num_loops=2, use_cache=False, return_loop_diagnostics=True)
        assert (out2.logits - out1.logits).abs().max().item() > 1e-3

        # Incremental decoding over 3 steps with num_loops=2 must not bloat KV cache
        cache = LastPassOnlyKVCache()
        vme(input_ids=x[:, :7], past_key_values=cache, use_cache=True, num_loops=2)
        vme(input_ids=x[:, 7:9], past_key_values=cache, use_cache=True, num_loops=2)
        vme(input_ids=x[:, 9:10], past_key_values=cache, use_cache=True, num_loops=2)
        for layer_idx in range(8):
            assert cache.get_seq_length(layer_idx) == 10


def test_adaptive_depth_gate_selective_routing() -> None:
    torch.manual_seed(11)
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
    loop_cfg = VME1LoopConfig(
        prelude_layers=2,
        core_layers=4,
        coda_layers=2,
        alpha_init=0.8,
        adaptive_gate_enabled=True,
        gate_threshold=0.5,
    )
    vme = VME1LoopForConditionalGeneration(base, loop_cfg)
    vme.eval()

    # Force gate to output low prob (0.1) for all samples -> System 1 early exit
    with torch.no_grad():
        vme.adaptive_gate.fc2.weight.zero_()
        vme.adaptive_gate.fc2.bias.fill_(-3.0)
        x = torch.randint(1, 128, (2, 6))
        out_sys1 = vme(input_ids=x, use_adaptive_gate=True, return_loop_diagnostics=True)
        assert out_sys1.effective_loops == 1
        assert bool(out_sys1.routed_to_pass2.any().item()) is False

        # Force gate to output high prob (>0.9) -> System 2 Pass 2
        vme.adaptive_gate.fc2.bias.fill_(3.0)
        out_sys2 = vme(input_ids=x, use_adaptive_gate=True, return_loop_diagnostics=True)
        assert out_sys2.effective_loops == 2
        assert bool(out_sys2.routed_to_pass2.all().item()) is True


def test_stage_parameter_freezing_and_checkpoint_roundtrip(tmp_path: Path) -> None:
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
        base, VME1LoopConfig(prelude_layers=2, core_layers=4, coda_layers=2)
    )

    s_warm = vme.configure_trainable_parameters("stage1_gate_warmup")
    assert s_warm["core_trainable_params"] == 0
    assert s_warm["trainable_params"] == s_warm["loop_bridge_trainable_params"]

    s_core = vme.configure_trainable_parameters("stage1_core_full_ft")
    assert s_core["core_trainable_params"] == s_core["core_total_params"]
    assert s_core["trainable_params"] == s_core["core_total_params"] + s_core["loop_bridge_trainable_params"]

    s_gate = vme.configure_trainable_parameters("stage4_gate_only")
    assert s_gate["trainable_params"] == s_gate["adaptive_gate_total_params"]
    assert s_gate["core_trainable_params"] == 0

    with torch.no_grad():
        vme.loop_alpha.fill_(0.42)
    saved = vme.save_vme_checkpoint(tmp_path / "ckpt")

    vme2 = VME1LoopForConditionalGeneration(
        SyntheticGemma4ForConditionalGeneration(syn_cfg),
        VME1LoopConfig(prelude_layers=2, core_layers=4, coda_layers=2),
    )
    vme2.load_vme_modules(saved)
    assert float(vme2.loop_alpha.item()) == pytest.approx(0.42, abs=1e-6)
