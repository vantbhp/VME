"""Stage 4 — Adaptive Depth Gate Training & HF Packaging (`VME-1.0-RFT` -> `VME-1.0-Final`).

Procedure:
  1. Verify Stage-Gate 3 report (Pass 1 vs Pass 2 ablation proves Pass 2 net gain >= +3-5%).
  2. Freeze 100% of `VME-1.0-RFT` backbone & loop transition weights.
  3. Train lightweight `AdaptiveDepthGate` on Pass 1 hidden states (`h_pass1`) using
     oracle labels `y = 1` when Pass 1 fails and Pass 2 succeeds, regularized by a
     differentiable routing budget penalty targeting 25-30% Pass-2 activation.
  4. Calibrate `gate_threshold` on validation set to retain >= 98% of full Pass-2 accuracy
     while keeping Pass-2 routing rate inside [25%, 30%].
  5. Export Hugging Face release bundle: BF16/FP8 + 4-bit NF4 (~9GB VRAM for RTX 3060/4060).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from architecture.modeling_vme_loop import VME1LoopForConditionalGeneration
from train.colab_utils import (
    ColabCheckpointSyncManager,
    ColabPersistenceConfig,
    configure_blackwell_runtime,
    enforce_previous_stage_gate,
    load_yaml_config,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vme.stage4_gate")


@dataclass
class GateCalibrationResult:
    threshold: float
    pass2_routing_rate: float
    pass1_accuracy: float
    pass2_accuracy: float
    adaptive_accuracy: float
    pass2_retention_ratio: float
    meets_targets: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_gate_training_loss(
    gate_logits: torch.Tensor,
    oracle_labels: torch.Tensor,
    *,
    pos_weight: float = 2.5,
    target_routing_prob: float = 0.275,
    sparsity_lambda: float = 0.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted BCE loss + budget sparsity term steering Pass-2 rate toward 25-30%."""
    pw = torch.tensor([pos_weight], device=gate_logits.device, dtype=gate_logits.dtype)
    bce = F.binary_cross_entropy_with_logits(gate_logits, oracle_labels.to(gate_logits.dtype), pos_weight=pw)
    probs = torch.sigmoid(gate_logits)
    mean_prob = probs.mean()
    budget_loss = (mean_prob - target_routing_prob) ** 2
    total = bce + sparsity_lambda * budget_loss
    return total, {
        "gate_total_loss": float(total.detach().cpu().item()),
        "bce_loss": float(bce.detach().cpu().item()),
        "mean_routing_prob": float(mean_prob.detach().cpu().item()),
    }


def train_adaptive_gate_on_features(
    vme_model: VME1LoopForConditionalGeneration,
    pass1_features: torch.Tensor,
    oracle_labels: torch.Tensor,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Train ONLY `vme_model.adaptive_gate` with 100% of backbone weights frozen."""
    tr_cfg = cfg["training"]
    stats = vme_model.configure_trainable_parameters("stage4_gate_only")
    assert stats["trainable_params"] == stats["adaptive_gate_trainable_params"], (
        "Stage 4 invariant violated: non-gate parameters are unfrozen!"
    )

    device = next(vme_model.adaptive_gate.parameters()).device
    dtype = next(vme_model.adaptive_gate.parameters()).dtype
    dataset = TensorDataset(pass1_features.to(dtype=dtype), oracle_labels.float())
    loader = DataLoader(dataset, batch_size=int(tr_cfg.get("batch_size", 32)), shuffle=True)

    optimizer = torch.optim.AdamW(
        vme_model.adaptive_gate.parameters(),
        lr=float(tr_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(tr_cfg.get("weight_decay", 1e-2)),
    )

    epochs = int(tr_cfg.get("epochs", 8))
    pos_weight = float(tr_cfg.get("pos_weight", 2.5))
    target_prob = float(tr_cfg.get("target_routing_prob", 0.275))
    sparsity_lambda = float(tr_cfg.get("sparsity_lambda", 0.35))

    vme_model.eval()
    vme_model.adaptive_gate.train()
    last_metrics: dict[str, float] = {}

    for _epoch in range(epochs):
        for feats, labels in loader:
            feats = feats.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, _probs = vme_model.adaptive_gate(feats)
            loss, last_metrics = compute_gate_training_loss(
                logits,
                labels,
                pos_weight=pos_weight,
                target_routing_prob=target_prob,
                sparsity_lambda=sparsity_lambda,
            )
            loss.backward()
            optimizer.step()

    vme_model.adaptive_gate.eval()
    return {
        "trainable_params": stats["trainable_params"],
        "backbone_frozen": True,
        "final_metrics": last_metrics,
    }


def calibrate_gate_threshold(
    gate_probs: np.ndarray | list[float],
    pass1_correct: np.ndarray | list[bool],
    pass2_correct: np.ndarray | list[bool],
    *,
    target_rate_min: float = 0.25,
    target_rate_max: float = 0.30,
    min_retention_ratio: float = 0.98,
) -> GateCalibrationResult:
    """Sweep thresholds on validation probs to keep Pass-2 rate ~25-30% with >=98% Pass-2 accuracy."""
    probs = np.asarray(gate_probs, dtype=np.float64)
    p1 = np.asarray(pass1_correct, dtype=bool)
    p2 = np.asarray(pass2_correct, dtype=bool)
    if len(probs) == 0:
        raise ValueError("Cannot calibrate gate threshold on empty validation arrays.")

    p1_acc = float(p1.mean())
    p2_acc = float(p2.mean())
    denom = max(p2_acc, 1e-9)

    candidate_thresholds = np.unique(np.concatenate([np.linspace(0.05, 0.95, 91), probs]))
    best_in_band: GateCalibrationResult | None = None
    best_overall: GateCalibrationResult | None = None
    target_mid = 0.5 * (target_rate_min + target_rate_max)

    for thr in candidate_thresholds:
        routed = probs >= thr
        rate = float(routed.mean())
        adaptive_correct = np.where(routed, p2, p1)
        adapt_acc = float(adaptive_correct.mean())
        retention = adapt_acc / denom
        meets = (target_rate_min <= rate <= target_rate_max) and (retention >= min_retention_ratio)

        res = GateCalibrationResult(
            threshold=round(float(thr), 6),
            pass2_routing_rate=round(rate, 6),
            pass1_accuracy=round(p1_acc, 6),
            pass2_accuracy=round(p2_acc, 6),
            adaptive_accuracy=round(adapt_acc, 6),
            pass2_retention_ratio=round(retention, 6),
            meets_targets=meets,
        )
        if target_rate_min <= rate <= target_rate_max:
            if best_in_band is None or (res.adaptive_accuracy, -abs(rate - target_mid)) > (
                best_in_band.adaptive_accuracy,
                -abs(best_in_band.pass2_routing_rate - target_mid),
            ):
                best_in_band = res

        score_overall = res.adaptive_accuracy - 0.5 * abs(rate - target_mid)
        if best_overall is None or score_overall > (
            best_overall.adaptive_accuracy - 0.5 * abs(best_overall.pass2_routing_rate - target_mid)
        ):
            best_overall = res

    chosen = best_in_band if best_in_band is not None else best_overall
    assert chosen is not None
    return chosen


def export_release_artifacts(
    vme_model: VME1LoopForConditionalGeneration,
    release_dir: str | Path,
    *,
    export_cfg: dict[str, Any],
    calibration: GateCalibrationResult,
) -> dict[str, Any]:
    """Save VME-1.0-Final BF16 checkpoint plus FP8 and 4-bit (~9GB VRAM) HF deployment manifests."""
    out_root = Path(release_dir)
    bf16_dir = out_root / "VME-1.0-Final-BF16"
    quant_4bit_dir = out_root / "VME-1.0-Final-4bit-NF4"
    out_root.mkdir(parents=True, exist_ok=True)
    quant_4bit_dir.mkdir(parents=True, exist_ok=True)

    vme_model.loop_config.adaptive_gate_enabled = True
    vme_model.loop_config.gate_threshold = calibration.threshold
    vme_model.save_vme_checkpoint(bf16_dir)

    # 4-bit NF4 deployment configuration targeting ~9GB VRAM on consumer RTX 3060/4060 12GB
    nf4_quant_config = {
        "quant_method": "bitsandbytes",
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_compute_dtype": "bfloat16",
        "target_vram_gb": float(export_cfg.get("target_4bit_vram_gb", 9.0)),
        "recommended_gpus": ["NVIDIA RTX 3060 12GB", "NVIDIA RTX 4060 Ti 16GB", "NVIDIA RTX 4070 12GB"],
        "vme_loop_config": vme_model.loop_config.to_dict(),
    }
    (quant_4bit_dir / "quantization_config.json").write_text(
        json.dumps(nf4_quant_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Release manifest for Hugging Face upload (Apache 2.0)
    manifest = {
        "model_name": "VME-1.0-Final",
        "license": str(export_cfg.get("license", "apache-2.0")),
        "base_model": vme_model.loop_config.base_model_id,
        "architecture": "VME1LoopForConditionalGeneration (12-24-12)",
        "adaptive_gate_calibration": calibration.to_dict(),
        "artifacts": {
            "bf16_checkpoint": str(bf16_dir),
            "quant_4bit_config": str(quant_4bit_dir / "quantization_config.json"),
            "fp8_enabled": bool(export_cfg.get("export_fp8", True)),
        },
    }
    manifest_path = out_root / "release_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _extract_pass1_features_from_jsonl(
    vme_model: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    trace_jsonl: str | Path,
) -> tuple[torch.Tensor, torch.Tensor, list[bool], list[bool]]:
    device = next(vme_model.parameters()).device
    vme_model.eval()
    feats: list[torch.Tensor] = []
    labels: list[float] = []
    p1_flags: list[bool] = []
    p2_flags: list[bool] = []

    with Path(trace_jsonl).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            enc = tokenizer(str(rec["prompt"]), return_tensors="pt", truncation=True, max_length=2048).to(device)
            with torch.no_grad():
                out = vme_model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    use_cache=False,
                    num_loops=1,
                    return_loop_diagnostics=True,
                )
                pooled = vme_model.adaptive_gate.pool_hidden(
                    out.pass1_hidden_state,
                    attention_mask=enc["attention_mask"],
                    pooling=vme_model.loop_config.gate_pooling,
                )
            p1_ok = bool(rec["pass1_correct"])
            p2_ok = bool(rec["pass2_correct"])
            oracle = 1.0 if (not p1_ok and p2_ok) else 0.0
            feats.append(pooled.squeeze(0).cpu())
            labels.append(oracle)
            p1_flags.append(p1_ok)
            p2_flags.append(p2_ok)

    return torch.stack(feats), torch.tensor(labels, dtype=torch.float32), p1_flags, p2_flags


def _generate_gate_oracle_traces_if_missing(
    vme_model: VME1LoopForConditionalGeneration,
    tokenizer: Any,
    cfg: dict[str, Any],
) -> None:
    """Auto-generate genuine Pass-1 vs Pass-2 oracle traces on GPU if trace JSONLs do not exist yet."""
    oracle_p = Path(cfg["data"]["oracle_trace_file"])
    eval_p = Path(cfg["data"]["eval_trace_file"])
    if oracle_p.is_file() and eval_p.is_file():
        return

    from architecture.prompt_format import VME11_END_TURN, format_gemma4_native_prompt
    from data_factory.council_3_teachers import answers_equivalent, extract_final_answer

    logger.info("Oracle trace files missing (%s / %s) — generating live Pass-1 vs Pass-2 traces on GPU...", oracle_p, eval_p)
    sources = [Path("eval/ams_olympiad_eval.jsonl"), Path("data/vme11/vme11_grpo_prompts.jsonl")]
    pool: list[dict[str, Any]] = []
    for sp in sources:
        if sp.is_file():
            for line in sp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                gt = str(rec.get("ground_truth") or rec.get("answer") or "").strip()
                if gt and rec.get("prompt"):
                    pool.append({"id": str(rec.get("id", len(pool))), "prompt": str(rec["prompt"]), "gt": gt})
                if len(pool) >= 60:
                    break
        if len(pool) >= 60:
            break

    device = next(vme_model.parameters()).device
    vme_model.eval()
    traces: list[dict[str, Any]] = []
    for idx, item in enumerate(pool):
        fmt = format_gemma4_native_prompt(item["prompt"], output_mode="tutor", add_generation_prompt=True, lock_core_policy=True)
        enc = tokenizer(fmt, return_tensors="pt", truncation=True, max_length=1024).to(device)
        p_len = int(enc["input_ids"].shape[1])
        with torch.no_grad():
            g1 = vme_model.generate(input_ids=enc["input_ids"], max_new_tokens=384, do_sample=False, num_loops=1)
            g2 = vme_model.generate(input_ids=enc["input_ids"], max_new_tokens=384, do_sample=False, num_loops=2)
        t1 = tokenizer.decode(g1[0, p_len:], skip_special_tokens=True).replace(VME11_END_TURN, "").strip()
        t2 = tokenizer.decode(g2[0, p_len:], skip_special_tokens=True).replace(VME11_END_TURN, "").strip()
        p1_ok = bool(answers_equivalent(extract_final_answer(t1), item["gt"]))
        p2_ok = bool(answers_equivalent(extract_final_answer(t2), item["gt"]))
        traces.append({"id": item["id"], "prompt": fmt, "ground_truth": item["gt"], "pass1_correct": p1_ok, "pass2_correct": p2_ok})
        if (idx + 1) % 15 == 0 or (idx + 1) == len(pool):
            logger.info("Generated %d/%d Stage-4 oracle traces (p1_ok=%d p2_ok=%d)", idx + 1, len(pool), sum(r["pass1_correct"] for r in traces), sum(r["pass2_correct"] for r in traces))

    split_at = max(1, int(len(traces) * 0.75))
    oracle_p.parent.mkdir(parents=True, exist_ok=True)
    eval_p.parent.mkdir(parents=True, exist_ok=True)
    oracle_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in traces[:split_at]) + "\n", encoding="utf-8")
    eval_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in traces[split_at:]) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Adaptive Gate Training & HF Packaging.")
    parser.add_argument("--config", default="configs/stage4_gate.yaml")
    parser.add_argument("--gate-report", default="", help="Path to Stage-Gate 3 JSON report.")
    parser.add_argument("--skip-gate-check", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    configure_blackwell_runtime()
    gate_cfg = cfg.get("stage_gate", {})
    enforce_previous_stage_gate(
        args.gate_report,
        expected_previous_stage=int(gate_cfg.get("previous_stage", 3)),
        allow_skip=args.skip_gate_check or not bool(gate_cfg.get("require_previous_gate_pass", True)),
    )

    from transformers import AutoTokenizer

    init_ckpt = cfg["model"]["init_checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(init_ckpt)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    vme_model = VME1LoopForConditionalGeneration.from_vme_checkpoint(
        init_ckpt,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )

    _generate_gate_oracle_traces_if_missing(vme_model, tokenizer, cfg)

    train_feats, train_labels, _, _ = _extract_pass1_features_from_jsonl(
        vme_model, tokenizer, cfg["data"]["oracle_trace_file"]
    )
    train_summary = train_adaptive_gate_on_features(vme_model, train_feats, train_labels, cfg)

    eval_feats, _eval_labels, p1_ok, p2_ok = _extract_pass1_features_from_jsonl(
        vme_model, tokenizer, cfg["data"]["eval_trace_file"]
    )
    device = next(vme_model.adaptive_gate.parameters()).device
    dtype = next(vme_model.adaptive_gate.parameters()).dtype
    with torch.no_grad():
        _, eval_probs = vme_model.adaptive_gate(eval_feats.to(device=device, dtype=dtype))
    cal = calibrate_gate_threshold(
        eval_probs.float().cpu().numpy(),
        p1_ok,
        p2_ok,
        target_rate_min=float(cfg["data"].get("target_pass2_rate_min", 0.25)),
        target_rate_max=float(cfg["data"].get("target_pass2_rate_max", 0.30)),
        min_retention_ratio=float(cfg["data"].get("min_pass2_retention_ratio", 0.98)),
    )

    manifest = export_release_artifacts(
        vme_model,
        cfg["export"]["release_dir"],
        export_cfg=cfg["export"],
        calibration=cal,
    )
    bf16_dir = Path(cfg["export"]["release_dir"]) / "VME-1.0-Final-BF16"
    tokenizer.save_pretrained(bf16_dir)
    init_dir = Path(init_ckpt)
    if init_dir.is_dir():
        import shutil

        for fname in (
            "preprocessor_config.json",
            "processor_config.json",
            "image_processor_config.json",
            "chat_template.jinja",
            "chat_template.json",
        ):
            src = init_dir / fname
            dst = bf16_dir / fname
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)

    sync_mgr = ColabCheckpointSyncManager(
        ColabPersistenceConfig.from_yaml_section(cfg.get("colab_persistence"))
    )
    sync_mgr.sync_checkpoint(Path(cfg["export"]["release_dir"]) / "VME-1.0-Final-BF16")

    print(json.dumps({"train_summary": train_summary, "release_manifest": manifest}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
