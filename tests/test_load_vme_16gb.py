"""Unit tests for VME-1.0 16 GB loader, safetensors loop modules, and OpenAI server helpers."""

from __future__ import annotations

from pathlib import Path

import torch

from architecture.modeling_vme_loop import (
    SyntheticGemma4Config,
    SyntheticGemma4ForConditionalGeneration,
    VME1LoopConfig,
    VME1LoopForConditionalGeneration,
)
from scripts.load_vme_16gb import select_compute_dtype
from scripts.serve_vme_openai import (
    build_openai_completion_payload,
    extract_prompt_from_messages,
)


def test_loop_modules_save_and_load_safetensors_zero_pickle(tmp_path: Path) -> None:
    cfg = SyntheticGemma4Config(num_hidden_layers=12, num_kv_shared_layers=3, hidden_size=32, intermediate_size=64)
    base = SyntheticGemma4ForConditionalGeneration(cfg)
    loop_cfg = VME1LoopConfig(prelude_layers=3, core_layers=6, coda_layers=3)
    model = VME1LoopForConditionalGeneration(base, loop_cfg)

    with torch.no_grad():
        model.loop_alpha.fill_(0.045)
        model.loop_transition_norm.weight.fill_(1.25)

    out_dir = model.save_vme_checkpoint(tmp_path / "ckpt_st")
    assert (out_dir / "vme_loop_modules.safetensors").exists()
    assert not (out_dir / "vme_loop_modules.pt").exists()

    base2 = SyntheticGemma4ForConditionalGeneration(cfg)
    model2 = VME1LoopForConditionalGeneration(base2, loop_cfg)
    model2.load_vme_modules(out_dir)

    assert torch.allclose(model2.loop_alpha, torch.tensor(0.045, dtype=model2.loop_alpha.dtype))
    assert torch.allclose(
        model2.loop_transition_norm.weight,
        torch.full_like(model2.loop_transition_norm.weight, 1.25),
    )


def test_select_compute_dtype_explicit_overrides() -> None:
    assert select_compute_dtype("bf16") == torch.bfloat16
    assert select_compute_dtype("fp16") == torch.float16
    assert select_compute_dtype("fp32") == torch.float32


def test_openai_server_message_extraction_and_payload() -> None:
    sys_p, user_p = extract_prompt_from_messages(
        [
            {"role": "system", "content": "Bạn là gia sư Toán."},
            {"role": "user", "content": "Giải x^2 - 4 = 0"},
        ]
    )
    assert sys_p == "Bạn là gia sư Toán."
    assert user_p == "Giải x^2 - 4 = 0"

    payload = build_openai_completion_payload(
        model_name="vantbhp/VME-1.0:mixed-16gb-qat",
        result={
            "text": "x = 2 hoặc x = -2",
            "prompt_tokens": 20,
            "completion_tokens": 9,
            "elapsed_sec": 0.5,
            "tokens_per_sec": 18.0,
            "loop_mode": "adaptive",
            "turboquant_kv": True,
        },
    )
    assert payload["object"] == "chat.completion"
    assert payload["choices"][0]["message"]["content"] == "x = 2 hoặc x = -2"
    assert payload["usage"]["total_tokens"] == 29
    assert payload["vme_diagnostics"]["turboquant_kv"] is True
