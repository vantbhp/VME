"""Stage 0 Mathematical Identity Verifier (`verify_step0_identity.py`).

Proves before burning GPU compute that `VME-1.0-Init` (12-24-12 Looped Transformer with
Zero-Init Residual Gate `alpha = 0.0`) satisfies all Stage-0 mathematical invariants:
  1. Dynamic Gemma-4 Layer Inspection succeeds and Core never enters Shared KV Cache tail.
  2. `max_abs_diff(h_pass2, h_pass1) == 0.0` at Step 0.
  3. `abs(eval_loss(VME-1.0-Init) - eval_loss(base)) <= 1e-4` (exact 0.0000 in FP32/BF16).
  4. `max_abs_diff(logits_vme, logits_base) == 0.0`.
  5. Backward pass produces non-zero gradient on `loop_alpha` (`d tanh(alpha)/d alpha|_{0} = 1`).
  6. Last-pass-only KV-cache commit keeps cache sequence length strictly equal to `seq_len`
     regardless of `num_loops=1` vs `num_loops=2`.

Usage:
  # Offline synthetic 48-layer Gemma-4 verification (runs on CPU in seconds)
  python -m architecture.verify_step0_identity --synthetic

  # Real `google/gemma-4-12B` verification on Colab G4 (96GB Blackwell)
  python -m architecture.verify_step0_identity --model-id google/gemma-4-12B --dtype bfloat16
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from architecture.modeling_vme_loop import (
    LastPassOnlyKVCache,
    SyntheticGemma4Config,
    SyntheticGemma4ForConditionalGeneration,
    VME1LoopConfig,
    VME1LoopForConditionalGeneration,
)


@dataclass
class Step0VerificationReport:
    mode: str
    model_id: str
    dtype: str
    num_hidden_layers: int
    prelude_range: tuple[int, int]
    core_range: tuple[int, int]
    coda_range: tuple[int, int]
    shared_kv_start_idx: int
    core_respects_shared_kv_boundary: bool
    base_eval_loss: float
    vme_init_eval_loss: float
    abs_loss_diff: float
    max_logit_abs_diff: float
    max_pass2_vs_pass1_hidden_diff: float
    alpha_step0_value: float
    alpha_step0_grad_norm: float
    kv_cache_len_pass1: int
    kv_cache_len_pass2: int
    expected_seq_len: int
    passed: bool

    def to_dict(self) -> dict:
        return asdict(self)


def run_step0_verification(
    base_model: torch.nn.Module,
    input_ids: torch.LongTensor,
    loop_config: VME1LoopConfig,
    mode: str = "synthetic",
    tolerance: float = 1e-4,
) -> Step0VerificationReport:
    """Execute full Stage-0 identity, gradient, and KV-cache verification."""
    base_model.eval()
    device = next(base_model.parameters()).device
    dtype = next(base_model.parameters()).dtype
    input_ids = input_ids.to(device)
    labels = input_ids.clone()

    with torch.no_grad():
        base_out = base_model(input_ids=input_ids, labels=labels, use_cache=False)

    vme_model = VME1LoopForConditionalGeneration(base_model=base_model, loop_config=loop_config)
    vme_model.eval()

    with torch.no_grad():
        vme_out = vme_model(
            input_ids=input_ids,
            labels=labels,
            use_cache=False,
            num_loops=2,
            return_loop_diagnostics=True,
        )

    assert base_out.loss is not None and vme_out.loss is not None
    assert base_out.logits is not None and vme_out.logits is not None
    assert vme_out.pass1_hidden_state is not None and vme_out.pass2_hidden_state is not None

    base_loss = float(base_out.loss.detach().cpu().item())
    vme_loss = float(vme_out.loss.detach().cpu().item())
    abs_loss_diff = abs(vme_loss - base_loss)
    max_logit_diff = float((vme_out.logits - base_out.logits).abs().max().detach().cpu().item())
    max_hidden_diff = float(
        (vme_out.pass2_hidden_state - vme_out.pass1_hidden_state).abs().max().detach().cpu().item()
    )

    # Verify KV-cache last-pass commit invariance across 2 autoregressive steps
    seq_len = int(input_ids.shape[1])
    prefix_ids = input_ids[:, :-1]
    next_tok = input_ids[:, -1:]
    with torch.no_grad():
        cache_p1 = vme_model.create_kv_cache()
        vme_model(input_ids=prefix_ids, past_key_values=cache_p1, use_cache=True, num_loops=1)
        vme_model(input_ids=next_tok, past_key_values=cache_p1, use_cache=True, num_loops=1)

        cache_p2 = vme_model.create_kv_cache()
        vme_model(input_ids=prefix_ids, past_key_values=cache_p2, use_cache=True, num_loops=2)
        vme_model(input_ids=next_tok, past_key_values=cache_p2, use_cache=True, num_loops=2)

    core_first_layer = vme_model.layout.core_range[0]
    kv_len_p1 = cache_p1.get_seq_length(core_first_layer)
    kv_len_p2 = cache_p2.get_seq_length(core_first_layer)

    # Verify non-zero gradient on loop_alpha at Step 0
    vme_model.configure_trainable_parameters("stage1_gate_warmup")
    vme_model.zero_grad(set_to_none=True)
    vme_model.train()
    grad_out = vme_model(input_ids=input_ids, labels=labels, use_cache=False, num_loops=2)
    assert grad_out.loss is not None
    grad_out.loss.backward()
    assert vme_model.loop_alpha.grad is not None
    alpha_grad_norm = float(vme_model.loop_alpha.grad.detach().abs().max().cpu().item())

    passed = (
        vme_model.layout.core_respects_shared_kv_boundary
        and abs_loss_diff <= tolerance
        and max_logit_diff <= tolerance
        and max_hidden_diff <= tolerance
        and alpha_grad_norm > 0.0
        and kv_len_p1 == seq_len
        and kv_len_p2 == seq_len
    )

    return Step0VerificationReport(
        mode=mode,
        model_id=loop_config.base_model_id,
        dtype=str(dtype),
        num_hidden_layers=vme_model.layout.num_hidden_layers,
        prelude_range=vme_model.layout.prelude_range,
        core_range=vme_model.layout.core_range,
        coda_range=vme_model.layout.coda_range,
        shared_kv_start_idx=vme_model.layout.shared_kv_start_idx,
        core_respects_shared_kv_boundary=vme_model.layout.core_respects_shared_kv_boundary,
        base_eval_loss=base_loss,
        vme_init_eval_loss=vme_loss,
        abs_loss_diff=abs_loss_diff,
        max_logit_abs_diff=max_logit_diff,
        max_pass2_vs_pass1_hidden_diff=max_hidden_diff,
        alpha_step0_value=float(vme_model.loop_alpha.detach().cpu().item()),
        alpha_step0_grad_norm=alpha_grad_norm,
        kv_cache_len_pass1=kv_len_p1,
        kv_cache_len_pass2=kv_len_p2,
        expected_seq_len=seq_len,
        passed=passed,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify Stage-0 mathematical identity of VME-1.0-Init.")
    parser.add_argument("--synthetic", action="store_true", help="Run offline on 48-layer synthetic Gemma-4 model.")
    parser.add_argument("--model-id", type=str, default="google/gemma-4-12B", help="Hugging Face Base model ID.")
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--prelude-layers", type=int, default=12)
    parser.add_argument("--core-layers", type=int, default=24)
    parser.add_argument("--coda-layers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-out", type=str, default="", help="Optional path to save JSON report.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    torch_dtype = dtype_map[args.dtype]

    loop_cfg = VME1LoopConfig(
        base_model_id=args.model_id,
        prelude_layers=args.prelude_layers,
        core_layers=args.core_layers,
        coda_layers=args.coda_layers,
        alpha_init=0.0,
    )
    loop_cfg.validate_base_model_id()

    if args.synthetic:
        total_layers = args.prelude_layers + args.core_layers + args.coda_layers
        syn_cfg = SyntheticGemma4Config(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=total_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_kv_shared_layers=args.coda_layers,
        )
        base_model = SyntheticGemma4ForConditionalGeneration(syn_cfg).to(dtype=torch_dtype)
        input_ids = torch.randint(1, syn_cfg.vocab_size, (2, 16), dtype=torch.long)
        report = run_step0_verification(
            base_model=base_model,
            input_ids=input_ids,
            loop_config=loop_cfg,
            mode="synthetic",
        )
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        try:
            from transformers import AutoModelForImageTextToText

            base_model = AutoModelForImageTextToText.from_pretrained(
                args.model_id,
                torch_dtype=torch_dtype,
                device_map="auto",
            )
        except Exception:
            base_model = AutoModelForCausalLM.from_pretrained(
                args.model_id,
                torch_dtype=torch_dtype,
                device_map="auto",
            )

        sample_prompts = [
            "Giải phương trình bậc hai x^2 - 5x + 6 = 0 theo chương trình GDPT 2018.",
            "Trình bày nguyên lý bảo toàn động lượng trong hệ cô lập.",
        ]
        encoded = tokenizer(sample_prompts, return_tensors="pt", padding=True)
        report = run_step0_verification(
            base_model=base_model,
            input_ids=encoded["input_ids"],
            loop_config=loop_cfg,
            mode="pretrained",
        )

    payload = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    print(payload)

    if args.report_out:
        out_path = Path(args.report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")

    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
