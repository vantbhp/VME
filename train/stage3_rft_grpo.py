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
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from architecture.modeling_vme_loop import VME1LoopForConditionalGeneration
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VMEGRPORewardEngine:
    """Deterministic verifiable reward scorer for Stage 3 GRPO rollouts."""

    def __init__(
        self,
        *,
        correct_answer_reward: float = 1.0,
        valid_json_clean_vi_reward: float = 0.3,
        token_budget_penalty: float = -0.5,
        rag_hallucination_penalty: float = -2.0,
        token_budget_limit: int = 1280,
    ) -> None:
        self.correct_answer_reward = correct_answer_reward
        self.valid_json_clean_vi_reward = valid_json_clean_vi_reward
        self.token_budget_penalty = token_budget_penalty
        self.rag_hallucination_penalty = rag_hallucination_penalty
        self.token_budget_limit = token_budget_limit

    def score_completion(
        self,
        completion: str,
        *,
        ground_truth: str,
        prompt: str = "",
        subject: str = "toan",
        rag_context: str = "",
        require_json_rubric: bool = True,
        token_count: int | None = None,
    ) -> RewardBreakdown:
        extracted = extract_final_answer(completion)
        is_correct = bool(ground_truth.strip()) and answers_equivalent(extracted, ground_truth)
        answer_r = self.correct_answer_reward if is_correct else 0.0

        rubric, _ = extract_json_rubric(completion)
        json_ok = (rubric is not None) if require_json_rubric else True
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

        total = round(answer_r + format_r + len_pen + halluc_pen, 6)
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
        )


def compute_grpo_advantages(rewards: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """Compute group-relative normalized advantages: `A_i = (r_i - mean(r)) / (std(r) + eps)`."""
    if rewards.ndim == 1:
        rewards = rewards.unsqueeze(0)
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)
    return (rewards - mean) / (std + eps)


def compute_grpo_policy_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> tuple[torch.Tensor, dict[str, float]]:
    """PPO-clipped GRPO surrogate loss with unbiased non-negative KL approximation."""
    log_ratio = policy_logps - old_logps.detach()
    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
    adv = advantages.detach()

    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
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
    enc = tokenizer(prompt_text, return_tensors="pt").to(device)
    prompt_ids = enc["input_ids"]
    prompt_len = int(prompt_ids.shape[1])
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos_id or 0)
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

        if eos_id is not None:
            next_tokens = torch.where(
                finished.unsqueeze(-1),
                torch.full_like(next_tokens, pad_id),
                next_tokens,
            )

        tok_list = next_tokens.squeeze(-1).tolist()
        for b_idx, tok_val in enumerate(tok_list):
            if not bool(finished[b_idx].item()):
                generated_per_seq[b_idx].append(int(tok_val))
                if eos_id is not None and int(tok_val) == int(eos_id):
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

    reward_engine = VMEGRPORewardEngine(
        correct_answer_reward=float(rew_cfg.get("correct_answer_sympy", 1.0)),
        valid_json_clean_vi_reward=float(rew_cfg.get("valid_json_and_clean_vi", 0.3)),
        token_budget_penalty=float(rew_cfg.get("token_budget_penalty", -0.5)),
        rag_hallucination_penalty=float(rew_cfg.get("rag_hallucination_penalty", -2.0)),
        token_budget_limit=int(cfg["data"].get("token_budget_limit", 1280)),
    )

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
    kl_beta = float(grpo_cfg.get("beta", 0.04))
    max_new_tokens = int(cfg["data"].get("max_completion_length", 1536))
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
        subj = str(item.get("subject", "toan"))
        mode = str(item.get("mode", "think"))
        req_json = bool(item.get("require_json_rubric", True))
        sys_p = build_system_prompt(
            subj,
            mode=mode,
            require_json_rubric=req_json,
            rag_context=rag_ctx,
        )
        formatted_prompt = f"### Hướng dẫn:\n{sys_p}\n\n### Câu hỏi:\n{prompt_text}\n\n### Trả lời:\n"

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
                require_json_rubric=bool(item.get("require_json_rubric", True)),
                token_count=r["completion_tokens"],
            )
            for r in rollouts
        ]
        raw_rewards = [b.total_reward for b in breakdowns]
        hit_rate = sum(1 for b in breakdowns if b.answer_reward > 0) / max(1, len(breakdowns))
        reward_tensor = torch.tensor(raw_rewards, dtype=torch.float32, device=device)
        mean_r = float(reward_tensor.mean().cpu().item())
        reward_std = float(reward_tensor.std(unbiased=False).cpu().item())
        reward_means.append(mean_r)
        answer_hits.append(hit_rate)

        if reward_std < 1e-5:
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

        advantages = compute_grpo_advantages(reward_tensor).squeeze(0)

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
