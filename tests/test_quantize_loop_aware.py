"""Unit tests for VME-1.0 4-Pillar Loop-Aware 16GB Quantization & Mini-QAT Recovery."""

from __future__ import annotations

import torch
import torch.nn as nn

from scripts.quantize_loop_aware_16gb import (
    RecoveryLoRALinear,
    ScaledQuantizedLinear,
    classify_module_precision,
)


def test_classify_module_precision_topology_12_24_12() -> None:
    # Prelude (0..11) -> 4-bit NF4
    assert classify_module_precision("base_model.model.language_model.layers.0.self_attn.q_proj") == "nf4"
    assert classify_module_precision("base_model.model.language_model.layers.11.mlp.down_proj") == "nf4"
    # Core (12..35, executed twice) -> 8-bit INT8
    assert classify_module_precision("base_model.model.language_model.layers.12.self_attn.q_proj") == "int8"
    assert classify_module_precision("base_model.model.language_model.layers.24.mlp.gate_proj") == "int8"
    assert classify_module_precision("base_model.model.language_model.layers.35.mlp.down_proj") == "int8"
    # Head Coda (36..43) -> 4-bit NF4
    assert classify_module_precision("base_model.model.language_model.layers.36.self_attn.k_proj") == "nf4"
    assert classify_module_precision("base_model.model.language_model.layers.43.mlp.up_proj") == "nf4"
    # Tail Coda (44..47, Inkling-style logit protection) -> 8-bit INT8
    assert classify_module_precision("base_model.model.language_model.layers.44.self_attn.o_proj") == "int8"
    assert classify_module_precision("base_model.model.language_model.layers.47.mlp.down_proj") == "int8"
    # Critical modules always BF16
    assert classify_module_precision("base_model.model.vision_tower.encoder.layers.0.self_attn.q_proj") == "bf16"
    assert classify_module_precision("base_model.model.multi_modal_projector.linear") == "bf16"
    assert classify_module_precision("base_model.lm_head") == "bf16"
    assert classify_module_precision("adaptive_gate.net.0") == "bf16"
    # All-NF4 mode puts all 48 language layers in nf4 while keeping vision/lm_head BF16
    assert classify_module_precision("base_model.model.language_model.layers.20.mlp.gate_proj", mode="all_nf4") == "nf4"
    assert classify_module_precision("base_model.lm_head", mode="all_nf4") == "bf16"


def test_scaled_quantized_linear_mathematical_invariance() -> None:
    torch.manual_seed(0)
    lin = nn.Linear(16, 8, bias=True).to(torch.bfloat16)
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    ref_out = lin(x)

    scale = torch.linspace(0.5, 2.0, 16, dtype=torch.float32)
    scaled_lin = nn.Linear(16, 8, bias=True).to(torch.bfloat16)
    with torch.no_grad():
        scaled_lin.weight.copy_((lin.weight.float() * scale.unsqueeze(0)).to(torch.bfloat16))
        scaled_lin.bias.copy_(lin.bias)
    wrapped = ScaledQuantizedLinear(scaled_lin, inv_scale=(1.0 / scale).to(torch.bfloat16))
    got_out = wrapped(x)
    assert torch.allclose(ref_out, got_out, atol=3e-2, rtol=3e-2)


def test_recovery_lora_zero_init_and_grad_flow() -> None:
    torch.manual_seed(0)
    base = nn.Linear(16, 8, bias=False).to(torch.bfloat16)
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    ref = base(x)

    rec = RecoveryLoRALinear(base, 16, 8, r=4, alpha=8.0)
    out = rec(x)
    assert torch.equal(out, ref)
    assert all(not p.requires_grad for p in base.parameters())

    loss = out.float().pow(2).mean()
    loss.backward()
    assert rec.lora_b.grad is not None and rec.lora_b.grad.abs().sum().item() > 0.0
