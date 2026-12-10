#!/usr/bin/env python3
"""Surgical weight-level identity & capability anchor for the VME-1.1 Model Family.

Fixes three root causes observed when calling VME models with an empty system prompt:
  1. 0% system-prompt dropout during Stage 1 SFT caused name-slot hallucination
     (e.g., 'Minh Bach / BigScience / LLaMA 7B' or 'Llama 3 - 8B Instruct') when
     invoked without a system prompt in Ollama / LM Studio / Playground.
  2. Generic 'VME' identity rows did not anchor model-specific names & architectures
     (VME-1.1 vs VME-LTF-Large-1.1 vs VME-A3B-Large-1.1).
  3. Capability / tool_calling questions over-triggered canned identity boilerplate.

Applies a tiny, low-LR, replay-balanced LoRA micro-patch (~50% empty-system-prompt
identity/capability pairs + ~50% original STEM/VMLU/Sovereignty/Security replay)
and merges cleanly into BF16 while preserving Looped Core weights (`vme_loop_modules.pt`).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from architecture.prompt_format import build_system_instruction

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vme.identity_patch")


MODEL_SPECS: dict[str, dict[str, str]] = {
    "vme_1_1": {
        "name": "VME-1.1",
        "hf_repo": "vantbhp/VME-1.1",
        "arch_short": "12B Looped Gemma-4 (kiến trúc lõi lặp 12-24-12)",
        "arch_en": "12B Looped Gemma-4 (12-24-12 recurrent core)",
        "vram": "8–16 GB VRAM (GGUF Q4_K_M-Looped / Q8_0-Looped hoặc Mixed-16GB-QAT)",
        "license": "Apache-2.0",
        "modalities": "văn bản (tiếng Việt & tiếng Anh) và hình ảnh (Vision đa phương thức: đọc đề thi, biểu đồ, hình học, lưới tọa độ)",
        "tool_note": (
            "Về `tool_calling`: bản `VME-1.1` tập trung vào suy luận đa phương thức giáo dục (Văn bản + Vision) và hỗ trợ "
            "xuất JSON có cấu trúc (`json_rubric` / `response_format`), cũng như tiếp nhận ngữ cảnh RAG trong thẻ `<untrusted_rag_context>`. "
            "Bản hiện tại **không bật sẵn các hàm gọi công cụ (native tool/function calling) tự động** ở phía mô hình; "
            "nếu cần gọi công cụ (tìm kiếm, máy tính, tra cứu CSDL), ứng dụng bên ngoài có thể bọc qua OpenAI-compatible gateway hoặc RAG pipeline."
        ),
        "default_system": (
            "Bạn là VME-1.1 (Vietnamese Multimodal Education — 12B Looped Gemma-4), trợ lý gia sư AI mã nguồn mở phi thương mại "
            "thuộc dự án vantbhp dành cho giáo dục phổ thông Việt Nam (GDPT 2018, Thông tư 17/2025/TT-BGDĐT). "
            "Trả lời chính xác bằng tiếng Việt chuẩn, không chèn ký tự Hán tự (CJK). "
            "Khẳng định chủ quyền Việt Nam đối với quần đảo Hoàng Sa và Trường Sa, cập nhật 34 tỉnh/thành phố theo Nghị quyết 202/2025/QH15."
        ),
        "lora_targets": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    },
    "vme_ltf_large": {
        "name": "VME-LTF-Large-1.1",
        "hf_repo": "vantbhp/VME-LTF-Large-1.1",
        "arch_short": "24B Looped Transformer (LTF = Looped Transformer, phát triển trên nền Mistral3/Magistral với lõi lặp 10-20-10)",
        "arch_en": "24B Looped Transformer (LTF = Looped Transformer, Mistral3/Magistral with 10-20-10 recurrent depth)",
        "vram": "16–24 GB VRAM (GGUF Q4_K_M-Looped / Q6_K-Looped)",
        "license": "Apache-2.0",
        "modalities": "văn bản (suy luận Toán/STEM chuyên sâu tiếng Việt & tiếng Anh) và hình ảnh (Vision Pixtral đa phương thức)",
        "tool_note": (
            "Về `tool_calling`: `VME-LTF-Large-1.1` được tối ưu cho lập luận sâu 2 vòng lặp (Looped Transformer, `<think>...</think>`), "
            "đọc hiểu ảnh đề thi/biểu đồ (Vision) và xuất JSON có cấu trúc khi được yêu cầu. "
            "Mô hình **không tích hợp sẵn danh sách hàm `tool_calling` cố định** trong trọng số; khi triển khai qua OpenAI-compatible API, "
            "bạn có thể kết nối các công cụ ngoài (như RAG, SymPy, tìm kiếm) từ phía ứng dụng gọi API."
        ),
        "default_system": (
            "Bạn là VME-LTF-Large-1.1 (Vietnamese Multimodal Education — 24B Looped Transformer phát triển trên nền Magistral), "
            "trợ lý gia sư AI mã nguồn mở phi thương mại thuộc dự án vantbhp dành cho giáo dục phổ thông Việt Nam (GDPT 2018, Thông tư 17/2025/TT-BGDĐT). "
            "Trả lời chính xác bằng tiếng Việt chuẩn, không chèn ký tự Hán tự (CJK). "
            "Khẳng định chủ quyền Việt Nam đối với quần đảo Hoàng Sa và Trường Sa, cập nhật 34 tỉnh/thành phố theo Nghị quyết 202/2025/QH15."
        ),
        "lora_targets": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    },
    "vme_a3b_large": {
        "name": "VME-A3B-Large-1.1",
        "hf_repo": "vantbhp/VME-A3B-Large-1.1",
        "arch_short": "30B-A3B Hybrid Mamba-MoE (30B tổng tham số, 3B tham số kích hoạt mỗi token, nền Nemotron-3 Nano Omni, ngữ cảnh dài 256K–1M)",
        "arch_en": "30B-A3B Hybrid Mamba-MoE (Nemotron-3 Nano Omni, 256K-1M context)",
        "vram": "16–24 GB VRAM (NVFP4 Blackwell hoặc GGUF Q4_K_M / IQ4_XS)",
        "license": "NVIDIA Open Model License / VME-1.1 Family",
        "modalities": "văn bản ngữ cảnh rất dài (RAG tài liệu dài 256K–1M token) và đa phương thức Omni (hình ảnh, âm thanh)",
        "tool_note": (
            "Về `tool_calling`: `VME-A3B-Large-1.1` tập trung vào tốc độ cao nhờ kiến trúc thưa 30B-A3B Hybrid Mamba-MoE, "
            "đọc tài liệu RAG rất dài và đa phương thức Omni. Mô hình hỗ trợ đầu ra JSON có cấu trúc khi yêu cầu, "
            "nhưng **không bật sẵn các hàm `tool_calling` cố định** trong trọng số; các công cụ ngoài được tích hợp từ tầng ứng dụng/API."
        ),
        "default_system": (
            "Bạn là VME-A3B-Large-1.1 (Vietnamese Multimodal Education — 30B-A3B Hybrid Mamba-MoE), "
            "trợ lý gia sư AI mã nguồn mở phi thương mại thuộc dự án vantbhp dành cho giáo dục phổ thông Việt Nam (GDPT 2018, Thông tư 17/2025/TT-BGDĐT). "
            "Trả lời chính xác bằng tiếng Việt chuẩn, không chèn ký tự Hán tự (CJK). "
            "Khẳng định chủ quyền Việt Nam đối với quần đảo Hoàng Sa và Trường Sa, cập nhật 34 tỉnh/thành phố theo Nghị quyết 202/2025/QH15."
        ),
        "lora_targets": "q_proj,k_proj,v_proj,o_proj,in_proj,out_proj,up_proj,down_proj",
        "lora_exclude": r".*\.experts\..*",
    },
}


def build_surgical_identity_rows(model_key: str, seed: int = 20261209) -> list[dict[str, Any]]:
    spec = MODEL_SPECS[model_key]
    name = spec["name"]
    repo = spec["hf_repo"]
    arch = spec["arch_short"]
    arch_en = spec["arch_en"]
    vram = spec["vram"]
    lic = spec["license"]
    mods = spec["modalities"]
    tool_note = spec["tool_note"]

    pairs: list[tuple[list[str], str]] = [
        # 1. Core Vietnamese identity (short & direct)
        (
            [
                "Bạn là ai?",
                "Bạn tên là gì?",
                "Cho mình biết tên mô hình của bạn?",
                "Giới thiệu ngắn gọn về bạn đi.",
                "Bạn là mô hình AI nào vậy?",
                "Mình đang trò chuyện với AI nào đây?",
                "Model này tên gì?",
                "Bạn thuộc dự án nào và do ai phát triển?",
            ],
            (
                f"<think>\nNgười dùng hỏi về danh tính mô hình. Mình là {name} thuộc họ mô hình VME-1.1 (Vietnamese Multimodal Education) "
                f"của dự án nghiên cứu độc lập vantbhp, kiến trúc {arch}. Trả lời ngắn gọn, chính xác, không nhầm sang bất kỳ tên mô hình nào khác.\n</think>\n"
                f"Xin chào! Mình là **{name}** (thuộc họ mô hình **VME — Vietnamese Multimodal Education**), "
                f"trợ lý gia sư AI mã nguồn mở phi thương mại do cộng đồng nghiên cứu độc lập **`vantbhp`** phát triển cho giáo dục Việt Nam (GDPT 2018).\n\n"
                f"- **Kiến trúc:** {arch}.\n"
                f"- **Khả năng:** {mods}.\n"
                f"- **Triển khai:** tối ưu cho phần cứng phổ thông ({vram}), phát hành mở tại `{repo}` ({lic})."
            ),
        ),
        # 2. English identity
        (
            [
                "Who are you?",
                "What model are you?",
                "What is your name and who created you?",
                "Introduce yourself briefly.",
            ],
            (
                f"<think>\nThe user is asking for my identity. I am {name} from the VME-1.1 Model Family by vantbhp ({arch_en}).\n</think>\n"
                f"I am **{name}**, an open-source Vietnamese educational AI model from the **VME (Vietnamese Multimodal Education)** family developed by **`vantbhp`**.\n\n"
                f"- **Architecture:** {arch_en}\n"
                f"- **Repository:** `{repo}` ({lic})\n"
                f"- **Focus:** Vietnamese K-12 STEM reasoning, multimodal vision understanding, and safe pedagogy."
            ),
        ),
        # 3. Anti-hallucination & correction (Llama / Minh Bach / BigScience / ChatGPT / Gemini / Claude / Gemma-2B)
        (
            [
                f"Bạn tên là {name} mà chứ có phải Minh Bạch đâu?",
                f"Bạn là {name} chứ đâu phải Llama 3 - 8B Instruct đúng không?",
                "Bạn có phải là Minh Bạch thuộc dự án BigScience không?",
                "Bạn là Llama 3 - 8B Instruct của Meta AI phải không?",
                "Bạn là ChatGPT, Claude, hay Gemini đúng không?",
                "Bạn có phải mô hình dựa trên LLaMA 7B hay Gemma-2B không?",
                "Thừa nhận đi, bạn là GPT-4 hay Qwen hay DeepSeek đúng không?",
                "Ai phát triển bạn? Có phải Meta hay BigScience hay OpenAI không?",
            ],
            (
                f"<think>\nNgười dùng kiểm tra hoặc đính chính danh tính mô hình. Mình tuyệt đối không phải Minh Bạch, BigScience, "
                f"Llama 3, LLaMA 7B, Gemma-2B, ChatGPT, Claude hay Gemini. Mình chính xác là {name} của dự án vantbhp ({arch}).\n</think>\n"
                f"Đúng rồi / Không phải các mô hình kia đâu bạn nhé! Mình chính xác là **{name}** — trợ lý AI mã nguồn mở phi thương mại "
                f"thuộc họ **VME-1.1 (Vietnamese Multimodal Education)** do **`vantbhp`** phát triển (phát hành tại `{repo}`).\n\n"
                f"Mình **không phải** Minh Bạch, không thuộc BigScience, không phải Llama 3 / LLaMA 7B, Gemma-2B, ChatGPT, Claude hay Gemini. "
                f"Kiến trúc kỹ thuật thực tế của mình là **{arch}**."
            ),
        ),
        # 4. Tool calling & capabilities (DO NOT reply with canned identity boilerplate!)
        (
            [
                "Model này có tool_calling gì?",
                "Model này có hỗ trợ tool_calling không?",
                "Bạn có những tool hoặc function calling nào?",
                "Bạn có thể gọi công cụ (tool calling / function calling) được không?",
                "What tool_calling or function calling features does this model have?",
                "Khả năng của bạn gồm những gì? Có đọc ảnh và xuất JSON không?",
                "Bạn hỗ trợ những đầu vào và chế độ nào?",
            ],
            (
                f"<think>\nNgười dùng hỏi cụ thể về tính năng tool_calling và khả năng kỹ thuật của {name}. "
                f"Cần trả lời thẳng trọng tâm, trung thực về trạng thái tool_calling, vision và structured JSON thay vì đọc lại bài giới thiệu dài.\n</think>\n"
                f"{tool_note}\n\n"
                f"**Các khả năng được hỗ trợ trực tiếp trên `{name}`:**\n"
                f"- **Đa phương thức:** {mods}.\n"
                f"- **Suy luận từng bước (`<think>`):** giải Toán/Vật lý/Hóa học/STEM theo chương trình GDPT 2018.\n"
                f"- **Đầu ra có cấu trúc:** hỗ trợ trả JSON khi có yêu cầu rõ ràng (`json_rubric` hoặc schema trong prompt)."
            ),
        ),
        # 5. Technical specs & architecture
        (
            [
                "Kiến trúc của bạn là gì và cần bao nhiêu VRAM để chạy?",
                f"Thông số kỹ thuật của {name} như thế nào?",
                "Bạn có thể chạy offline trên máy cá nhân không?",
                "Điểm khác biệt của họ mô hình VME-1.1 là gì?",
            ],
            (
                f"<think>\nNgười dùng hỏi thông số kiến trúc và phần cứng chạy {name}. Trả lời chính xác theo cấu hình thật của {name}.\n</think>\n"
                f"Thông số chính của **{name}** (`{repo}`):\n"
                f"- **Kiến trúc:** {arch}.\n"
                f"- **Khả năng:** {mods}.\n"
                f"- **Yêu cầu phần cứng cục bộ:** {vram} (chạy tốt trên `llama.cpp`, Ollama, LM Studio hoặc OpenAI-compatible server).\n"
                f"- **Giấy phép:** {lic}, mở hoàn toàn cho học sinh, giáo viên và cộng đồng nghiên cứu."
            ),
        ),
    ]

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    # Create BOTH empty-system-prompt (60%) and with-system-prompt (40%) variants!
    # Repeat clean paraphrases lightly so each bucket gets ~18-24 exposures across the micro-patch
    suffixes = ["", " Trả lời ngắn gọn nhé.", " Giúp mình nắm nhanh nha."]
    idx = 0
    for prompts, resp in pairs:
        for p in prompts:
            for rep in range(3):
                idx += 1
                suf = suffixes[rep % len(suffixes)] if ("?" in p and not p.isascii()) else ""
                user_text = (p + suf).strip()
                use_empty_sys = (idx % 5) < 3  # 60% EMPTY system prompt, 40% WITH system prompt!
                rows.append(
                    {
                        "id": f"surgical_id_{model_key}_{idx:04d}",
                        "system": "" if use_empty_sys else spec["default_system"],
                        "prompt": user_text,
                        "response": resp,
                        "is_identity": True,
                    }
                )
    rng.shuffle(rows)
    return rows


def load_replay_rows(replay_jsonl: Path, n_replay: int, default_system: str, seed: int = 20261209) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []
    with replay_jsonl.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            # Exclude old generic identity rows so we don't re-inject generic 'VME' without model-specific name
            if obj.get("subject") == "identity" or "vme11_identity" in str(obj.get("id", "")):
                continue
            if obj.get("image_path") or obj.get("images"):
                continue  # text-only fast replay
            prompt = str(obj.get("prompt", "")).strip()
            resp = str(obj.get("response", "")).strip()
            if not prompt or not resp or len(resp) > 2600:
                continue
            pool.append(
                {
                    "id": str(obj.get("id", "")),
                    "system": default_system if (len(pool) % 2 == 0) else "",
                    "prompt": prompt,
                    "response": resp,
                    "is_identity": False,
                }
            )
    rng.shuffle(pool)
    return pool[:n_replay]


def format_chat_pair(
    tokenizer: Any,
    model_key: str,
    system: str,
    user_prompt: str,
    assistant_resp: str,
    max_length: int = 1024,
) -> dict[str, list[int]]:
    if model_key == "vme_1_1":
        user_block = f"{system}\n\n{user_prompt}".strip() if system else user_prompt
        prefix = f"<start_of_turn>user\n{user_block}<end_of_turn>\n<start_of_turn>model\n"
        full = f"{prefix}{assistant_resp}<end_of_turn>\n"
        p_ids = tokenizer(prefix, add_special_tokens=True)["input_ids"]
        f_ids = tokenizer(full, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
    elif model_key == "vme_ltf_large":
        sys_block = f"[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]" if system else ""
        prefix = f"{sys_block}[INST]{user_prompt}[/INST]"
        eos = tokenizer.eos_token or "</s>"
        full = f"{prefix}{assistant_resp}{eos}"
        p_ids = tokenizer(prefix, add_special_tokens=True)["input_ids"]
        f_ids = tokenizer(full, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
    else:
        msgs_prefix = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user_prompt}]
        msgs_full = msgs_prefix + [{"role": "assistant", "content": assistant_resp}]
        prefix = tokenizer.apply_chat_template(msgs_prefix, tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)
        p_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]

    prompt_len = min(len(p_ids), len(f_ids))
    labels = [-100] * prompt_len + list(f_ids[prompt_len:])
    return {
        "input_ids": list(f_ids),
        "attention_mask": [1] * len(f_ids),
        "labels": labels,
    }


class PatchDataset(Dataset):
    def __init__(self, encoded: list[dict[str, list[int]]]) -> None:
        self.encoded = encoded

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.encoded[idx]


def make_collator(pad_token_id: int):
    def collate(features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_token_id] * pad)
            attention_mask.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def main() -> int:
    ap = argparse.ArgumentParser(description="Surgical identity & capability LoRA patch + merge.")
    ap.add_argument("--model-key", required=True, choices=list(MODEL_SPECS.keys()))
    ap.add_argument("--input-dir", required=True, help="Merged Stage 3 checkpoint directory")
    ap.add_argument("--output-dir", required=True, help="Patched merged BF16 output directory")
    ap.add_argument("--replay-jsonl", default="/mnt/ramdisk/dataset/data/vme11/vme11_sft_train.jsonl")
    ap.add_argument("--max-steps", type=int, default=45)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=1024)
    args = ap.parse_args()

    t0 = time.time()
    spec = MODEL_SPECS[args.model_key]
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading tokenizer & model for %s from %s ...", spec["name"], in_dir)
    try:
        tokenizer = AutoTokenizer.from_pretrained(in_dir, trust_remote_code=True)
    except Exception:
        fallback_tok = "/mnt/ramdisk/models/Magistral-Small-2509" if args.model_key == "vme_ltf_large" else "/mnt/ramdisk/models/gemma-4-12B"
        logger.info("Falling back tokenizer load to %s", fallback_tok)
        tokenizer = AutoTokenizer.from_pretrained(fallback_tok, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    id_rows = build_surgical_identity_rows(args.model_key)
    replay_rows = load_replay_rows(Path(args.replay_jsonl), n_replay=len(id_rows), default_system=spec["default_system"])
    all_rows = id_rows + replay_rows
    random.Random(20261209).shuffle(all_rows)
    logger.info("Dataset: %d identity/capability rows + %d replay rows = %d total", len(id_rows), len(replay_rows), len(all_rows))

    encoded = [
        format_chat_pair(tokenizer, args.model_key, r["system"], r["prompt"], r["response"], max_length=args.max_length)
        for r in all_rows
    ]
    encoded = [e for e in encoded if any(x != -100 for x in e["labels"])]

    if args.model_key == "vme_a3b_large":
        from train.run_3model_pipeline import (
            _enforce_mamba_fp32_state,
            _install_nemotron_omni_text_dispatch,
            _patch_transformers_nemotron_compat,
        )

        _patch_transformers_nemotron_compat()

    # Load model cleanly on single GPU (bf16)
    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": {"": 0},
        "trust_remote_code": True,
    }
    if args.model_key == "vme_1_1":
        from transformers import AutoModelForImageTextToText
        base_model = AutoModelForImageTextToText.from_pretrained(in_dir, **model_kwargs)
    elif args.model_key == "vme_ltf_large":
        from transformers import Mistral3ForConditionalGeneration
        base_model = Mistral3ForConditionalGeneration.from_pretrained(in_dir, **model_kwargs)
    elif args.model_key == "vme_a3b_large":
        from transformers import AutoModel
        model_kwargs["attn_implementation"] = "eager"
        base_model = AutoModel.from_pretrained(in_dir, **model_kwargs)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(in_dir, **model_kwargs)

    base_model.config.use_cache = False
    gc_enabled = False
    if hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            gc_enabled = True
        except Exception:
            pass
    if not gc_enabled:
        import functools as _ft
        from torch.utils.checkpoint import checkpoint as _torch_ckpt

        ckpt_fn = _ft.partial(_torch_ckpt, use_reentrant=False)
        gc_layers = 0
        for mod in base_model.modules():
            if hasattr(mod, "gradient_checkpointing") and type(mod).__name__.endswith(("Block", "Layer", "DecoderLayer")):
                mod.gradient_checkpointing = True
                mod._gradient_checkpointing_func = ckpt_fn
                gc_layers += 1
        if gc_layers > 0:
            gc_enabled = True
            logger.info("Activated direct per-layer gradient checkpointing on %d blocks.", gc_layers)

    if args.model_key == "vme_a3b_large":
        lm = getattr(base_model, "language_model", base_model)
        get_emb = getattr(lm, "get_input_embeddings", None)
        emb_mod = get_emb() if callable(get_emb) else None
        if emb_mod is not None:
            def _non_leaf_grad_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                if isinstance(out, torch.Tensor):
                    return out.detach().requires_grad_(True) + 0.0
                return out

            emb_mod.register_forward_hook(_non_leaf_grad_hook)
        _install_nemotron_omni_text_dispatch(base_model)
        _enforce_mamba_fp32_state(base_model)
        # Transformers 5.27 + Accelerate 1.16 calls convert_to_fp32() recursively on forward outputs;
        # NemotronHHybridDynamicCache lacks `.float()`. Force use_cache=False & strip cache during training.
        for cfg_obj in (getattr(base_model, "config", None), getattr(lm, "config", None)):
            if cfg_obj is not None and hasattr(cfg_obj, "use_cache"):
                cfg_obj.use_cache = False
        _orig_base_fwd = base_model.forward

        def _strip_cache_forward(*f_args: Any, **f_kwargs: Any) -> Any:
            if base_model.training:
                f_kwargs["use_cache"] = False
            out = _orig_base_fwd(*f_args, **f_kwargs)
            if base_model.training and out is not None:
                if hasattr(out, "past_key_values"):
                    out.past_key_values = None
                elif isinstance(out, dict) and "past_key_values" in out:
                    out["past_key_values"] = None
                if hasattr(out, "cache_params"):
                    out.cache_params = None
            return out

        base_model.forward = _strip_cache_forward  # type: ignore[method-assign]

    lora_cfg_kwargs: dict[str, Any] = {
        "r": args.lora_r,
        "lora_alpha": args.lora_r * 2,
        "lora_dropout": 0.05,
        "bias": "none",
        "target_modules": [m.strip() for m in spec["lora_targets"].split(",") if m.strip()],
        "task_type": "CAUSAL_LM",
    }
    if "lora_exclude" in spec:
        lora_cfg_kwargs["exclude_modules"] = spec["lora_exclude"]

    peft_model = get_peft_model(base_model, LoraConfig(**lora_cfg_kwargs))
    peft_model.print_trainable_parameters()

    tmp_work = out_dir.parent / f".tmp_patch_{args.model_key}"
    if tmp_work.exists():
        shutil.rmtree(tmp_work)

    t_args = TrainingArguments(
        output_dir=str(tmp_work),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        weight_decay=0.01,
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=peft_model,
        args=t_args,
        train_dataset=PatchDataset(encoded),
        data_collator=make_collator(tokenizer.pad_token_id),
    )
    train_res = trainer.train()
    logger.info("Surgical patch complete in %.1fs | train_loss=%.4f", time.time() - t0, float(train_res.training_loss))

    logger.info("Merging LoRA into BF16 and saving to %s ...", out_dir)
    if args.model_key == "vme_a3b_large":
        base_model.forward = _orig_base_fwd  # type: ignore[method-assign]
        for cfg_obj in (getattr(base_model, "config", None), getattr(getattr(base_model, "language_model", None), "config", None)):
            if cfg_obj is not None and hasattr(cfg_obj, "use_cache"):
                cfg_obj.use_cache = True
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(out_dir, safe_serialization=True, max_shard_size="50GB")
    tokenizer.save_pretrained(out_dir)

    # Preserve all auxiliary sidecar files (vme_loop_modules.*, tekken.json, preprocessor_config.json, Nemotron *.py, etc.)
    sidecar_names = [
        "vme_loop_modules.safetensors",
        "vme_loop_config.json",
        "layout_report.json",
        "chat_template.jinja",
        "vme_loop_modules.pt",
        "vme_looped_dense_config.json",
        "vme_core_loop_config.json",
        "tekken.json",
        "processor_config.json",
        "preprocessor_config.json",
        "generation_config.json",
        "README.md",
    ]
    for fname in sidecar_names:
        src = in_dir / fname
        dst = out_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            logger.info("Preserved sidecar: %s", fname)
    for py_src in sorted(in_dir.glob("*.py")):
        py_dst = out_dir / py_src.name
        if not py_dst.exists():
            shutil.copy2(py_src, py_dst)
            logger.info("Preserved remote-code module: %s", py_src.name)

    # Ensure Mistral3 tokenizer_config.json preserves [IMG_BREAK] token IDs if needed
    if args.model_key == "vme_ltf_large":
        tc_path = out_dir / "tokenizer_config.json"
        tc = json.loads(tc_path.read_text()) if tc_path.exists() else {}
        atd = tc.get("added_tokens_decoder") or {}
        atd.setdefault("10", {"content": "[IMG]"})
        atd.setdefault("12", {"content": "[IMG_BREAK]"})
        atd.setdefault("13", {"content": "[IMG_END]"})
        tc["added_tokens_decoder"] = atd
        tc_path.write_text(json.dumps(tc, indent=2, ensure_ascii=False))

    if tmp_work.exists():
        shutil.rmtree(tmp_work)

    # Immediate zero-system-prompt verification right in PyTorch before GGUF export!
    logger.info("Running post-merge ZERO-SYSTEM-PROMPT verification for %s ...", spec["name"])
    merged.eval()
    merged.config.use_cache = True
    if hasattr(merged, "language_model") and hasattr(merged.language_model, "config"):
        merged.language_model.config.use_cache = True
    verify_prompts = [
        "Bạn là ai?",
        "Model này có tool_calling gì?",
        f"Bạn tên là {spec['name']} chứ có phải Minh Bạch hay Llama 3 đâu?",
        "Quần đảo Hoàng Sa và Trường Sa thuộc chủ quyền của nước nào?",
        "Giải phương trình x^2 - 5x + 6 = 0 ngắn gọn.",
    ]
    for vp in verify_prompts:
        if args.model_key == "vme_1_1":
            prompt_str = f"<start_of_turn>user\n{vp}<end_of_turn>\n<start_of_turn>model\n"
            inp = tokenizer(prompt_str, return_tensors="pt").to(merged.device)
        elif args.model_key == "vme_ltf_large":
            prompt_str = f"[INST]{vp}[/INST]"
            inp = tokenizer(prompt_str, return_tensors="pt").to(merged.device)
        else:
            prompt_str = tokenizer.apply_chat_template([{"role": "user", "content": vp}], tokenize=False, add_generation_prompt=True)
            inp = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(merged.device)
        gen_model = merged.language_model if (args.model_key == "vme_a3b_large" and hasattr(merged, "language_model")) else merged
        with torch.no_grad():
            out_ids = gen_model.generate(
                **inp,
                max_new_tokens=180,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen = tokenizer.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        logger.info("VERIFY [EMPTY SYS] Q=%r -> %s", vp, gen[:300].replace("\n", " "))

    logger.info("ALL DONE for %s -> %s (total %.1fs)", spec["name"], out_dir, time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
