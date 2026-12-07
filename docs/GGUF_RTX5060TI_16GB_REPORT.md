# VME-1.0 GGUF: Deployment and Performance Report (`llama.cpp`, 16 GB GPU)

> **Provenance:** Independent community hardware verification submitted on **2026-12-07** on an **NVIDIA GeForce RTX 5060 Ti 16 GB** testing the official `vantbhp/VME-1.0-GGUF` files (SHA-256 checksums independently matched against Hugging Face). Archived verbatim below with Maintainer Diagnostic Notes for downstream users and the `VME-1.1` roadmap.

| Item | Value |
|---|---|
| Date | 2026-12-07 |
| Model | `vantbhp/VME-1.0-GGUF`, official file `VME-1.0-Mixed-16GB-Q8_0-Q4_K_M.gguf` |
| Also tested | `VME-1.0-Q4_K_M.gguf` |
| Vision projector | `mmproj-VME-1.0-bf16.gguf` |
| Inference engine | `llama.cpp` `llama-server`, build `36e36e6` |
| GPU | NVIDIA RTX 5060 Ti 16 GB |

---

## Maintainer Diagnostic Notes (Verified Root Causes in `VME-1.0`)

1. **Missing GGUF `chat_template` & `<|im_end|>` stop string:** Base `google/gemma-4-12B` ships with `chat_template: null`, and `VME-1.0` Stages 1–4 were trained using the Vietnamese Markdown prompt format (`### Hướng dẫn:\n...\n\n### Câu hỏi:\n...\n\n### Trả lời:\n`) terminated by Gemma's native `<eos>` token. When prompted in ChatML (`configs/chatml.jinja`), the model echoes `<|im_end|>` as 6 ordinary tokens rather than `<eos>`, so **`-r "<|im_end|>"` is mandatory** for ChatML clients. We now ship both [`configs/vme_prompt.jinja`](../configs/vme_prompt.jinja) (native training template, terminates cleanly on `<eos>`) and [`configs/chatml.jinja`](../configs/chatml.jinja) (verified in this report with `-r "<|im_end|>"`) in both GitHub and `vantbhp/VME-1.0-GGUF`.
2. **Occasional trailing JSON block (`final_answer`, `steps`, `rubric_score_max`, `pedagogical_hint`):** Confirmed in our data audit — all `5,288/5,288` Stage-1 3-Teacher Council consensus samples retained the `RubricJSONSchema` block used during rejection sampling. Applications may strip trailing fenced ```` ```json ```` blocks for free-form chat; this will be cleanly separated via explicit structured-output control in `VME-1.1`.
3. **Vietnamese Vision spatial grounding:** Stage 1–3 training data contained `0` Vietnamese multimodal image-text samples (`has_image = 0`), so `mmproj-VME-1.0-bf16.gguf` inherits base Gemma-4-12B vision alignment directly. Vietnamese diagram/formula multimodal fine-tuning is tracked for `VME-1.1`.
4. **Single-pass vs. 12-24-12 Looped execution:** Standard `llama.cpp` executes 48 layers in a single pass. Full 2-pass 72-layer Looped Core + Stage-4 Adaptive Depth Gate + TurboQuant-3bit KV cache is available via `scripts/load_vme_16gb.py` and `scripts/serve_vme_openai.py`.

---

## 1. Summary

**Maximum context**
- 262,144 tokens per request, the model's trained context length.
- A needle-in-a-haystack test was answered correctly at both 119,578 and 254,006 prompt tokens.

**Concurrency (recommended configuration)**
- Setup: Mixed-16GB weights, 12 parallel slots sharing one 262K KV cache (`--kv-unified`), KV cache quantized to `q8_0`.
- VRAM: 15.5 GB.
- Result: 12 concurrent requests reached 249 tok/s aggregate, about 25 tok/s per request, with no errors.

**Higher-concurrency option**
- With the KV cache at `q4_0`, 32 slots fit in the same VRAM: 377 tok/s aggregate, about 16 tok/s per request.
- Trade-off: long-prompt processing is about 28% slower, and there may be a small quality cost.

**Prompt format**
- The GGUF ships without a chat template. When prompted in ChatML, `<|im_end|>` must be set as a stop string (`-r "<|im_end|>"`); without it, generation does not stop.

**Vision**
- Works through `mmproj`. So far it has only been tested on a simple color image.

## 2. Test environment

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB (16,311 MiB) |
| GPU driver | 580.178.04 |
| GPU power limit | 180 W |
| GPU link | PCIe Gen5 |
| CPU | AMD Ryzen 9 7900X (12 cores / 24 threads) |
| System RAM | 30 GB |
| Storage | NVMe SSD, GIGABYTE G3NVMEV2256G (256 GB) |
| OS | Ubuntu Linux |
| Engine | `llama.cpp` build `36e36e6`, CUDA backend, Flash Attention on, all layers on GPU (`-ngl 999`) |

### 2.1 Storage throughput

| Test | Result |
|---|---|
| Sequential read, cold page cache (9.6 GiB model file) | 1.1 GB/s (8.99 s) |
| Sequential write, direct I/O, 4 GiB | 3.2 GB/s (1.33 s) |

### 2.2 Model load time

Measured from server start to a healthy `/health` response, using the recommended configuration.

| Condition | Time |
|---|---|
| Cold (file not in page cache) | 10.3 s |
| Warm | 5.2 s |

### 2.3 Files tested

All `sha256` checksums match the Hugging Face repository (`vantbhp/VME-1.0-GGUF`).

| File | Size | `sha256` |
|---|---|---|
| `VME-1.0-Mixed-16GB-Q8_0-Q4_K_M.gguf` | 10,328,267,296 B (9.6 GiB) | `76f9194c66b2c9e57eacb0c598abfae88b555ad05ecc70f9613e814eb507a56b` |
| `VME-1.0-Q4_K_M.gguf` | 7,381,359,136 B (6.9 GiB) | `6e10ccb68bbe8b9ed1326fe9564c54c707c495afb56a0c878c86f03b9abaf9d1` |
| `mmproj-VME-1.0-bf16.gguf` | 175,115,232 B (167 MiB) | `f11f5ddd8229cd01be09b019917f189fe1dcb490d813e3ef974f042369d6960e` |

## 3. Model characteristics relevant to inference

**Base and size**
- Gemma-4-12B "looped" architecture (12-24-12 layers), 11.91 B parameters.

**Execution in `llama.cpp`**
- `llama.cpp` runs the model as a single pass over 48 layers.
- The looped execution of the middle block in the reference implementation needs custom Python code and is not available in `llama.cpp`. Output quality may therefore differ from the reference implementation.

**Attention layout**
- 40 sliding-window layers with a 1,024-token window.
- 8 global layers, each with a single KV head (K shared with V, key length 512).

**KV cache footprint**
- About 11.2 KB per token at `q8_0`, plus about 222 MiB per slot for the sliding-window cache.
- This small footprint is what lets the full 262K context fit on a 16 GB card.

**Chat format**
- The GGUF metadata contains no chat template.
- When prompted in ChatML, the model emits `<|im_end|>` at the end of a turn. In the Gemma vocabulary this is 6 ordinary tokens, not an EOS token, so it must be passed as a stop string (`-r "<|im_end|>"`). Without the stop string, the model keeps generating fabricated follow-up turns.

### 3.1 ChatML template used (`chatml.jinja`)

```jinja
{%- for message in messages -%}
{%- if message.content is string -%}{%- set c = message.content -%}{%- else -%}{%- set c = message.content | map(attribute="text") | select("defined") | join("\n") -%}{%- endif -%}
{{- "<|im_start|>" + message.role + "\n" + c + "<|im_end|>\n" -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- "<|im_start|>assistant\n" -}}{%- endif -%}
```

## 4. VRAM usage

All values are VRAM in use after loading, as reported by `nvidia-smi`. Flash Attention was on and all layers were on the GPU. "OOM" means the configuration did not fit in 16 GB.

### 4.1 Mixed-16GB, single slot

| Context | KV `f16` | KV `q8_0` | KV `q4_0` |
|---|---|---|---|
| 8K | — | 10,794 MiB | — |
| 32K | — | 11,028 MiB | — |
| 128K | — | 12,132 MiB | — |
| 262K | 15,292 MiB | 13,604 MiB | 12,460 MiB |

### 4.2 Mixed-16GB, multiple slots sharing one 262K KV cache (`--kv-unified`)

| Slots | KV `q8_0` | KV `q4_0` |
|---|---|---|
| 4 | 14,116 MiB | — |
| 8 | 14,800 MiB | — |
| **12** | **15,488 MiB (recommended)** | — |
| 16 | OOM | 13,824 MiB |
| 24 | — | 14,564 MiB |
| 32 | — | 15,280 MiB |

### 4.3 Mixed-16GB, fixed per-slot context (KV `q8_0`)

| Slots × context per slot | VRAM |
|---|---|
| 2 × 128K | 13,730 MiB |
| 4 × 64K | 14,176 MiB |
| 8 × 32K | 15,164 MiB |
| 12 × 32K | OOM |
| 16 × 16K | OOM |

A shared KV cache is far more efficient. With 12 slots, each request can still use up to 262K tokens. With a fixed per-slot split, only 8 slots × 32K fit.

### 4.4 `Q4_K_M` (KV `q8_0`)

| Configuration | VRAM |
|---|---|
| 1 slot × 262K | 10,794 MiB |
| Shared 262K cache, 16 slots | 13,358 MiB |
| Shared 262K cache, 24 slots | 14,738 MiB |
| Shared 262K cache, 32 slots | OOM |

## 5. Concurrency

**Method**
- N simultaneous requests to `/v1/chat/completions`.
- Each request had a short prompt and generated 512 tokens.

**Result:** every request completed successfully at every concurrency level.

### 5.1 Mixed-16GB, KV `q8_0`, 12 slots, shared 262K cache (recommended)

| Concurrent requests | Aggregate tok/s | Per-request tok/s | Slowest request |
|---|---|---|---|
| 1 | 36.9 | 37.2 | 13.9 s |
| 4 | 124.4 | 32.6 | 15.9 s |
| 8 | 191.8 | 29.0 | 19.1 s |
| 12 | 248.9 | 25.2 | 22.8 s |

GPU at 12 concurrent requests:

| Metric | Value |
|---|---|
| Power (average / max) | 141 W / 170 W |
| SM utilization (average) | 89% |
| Memory bandwidth utilization (average) | 81% |
| VRAM | 15,500 MiB |

### 5.2 Mixed-16GB, KV `q4_0`, 32 slots, shared 262K cache

| Concurrent requests | Aggregate tok/s | Per-request tok/s | Slowest request |
|---|---|---|---|
| 16 | 324.9 | 22.0 | 24.1 s |
| 24 | 356.2 | 18.2 | 33.1 s |
| 32 | 376.7 | 15.8 | 39.8 s |

GPU during this run:

| Metric | Value |
|---|---|
| Power (average / max) | 117 W / 134 W |
| SM utilization (average) | 78% |
| Memory bandwidth utilization (average) | 67% |
| VRAM | 15,294 MiB |

### 5.3 `Q4_K_M`, KV `q8_0`, 24 slots, shared 262K cache

| Concurrent requests | Aggregate tok/s | Per-request tok/s | Slowest request |
|---|---|---|---|
| 1 | 49.5 | 49.9 | 10.3 s |
| 12 | 306.9 | 30.3 | 17.5 s |
| 24 | 403.6 | 20.6 | 28.8 s |

## 6. Long-context test

**Method**
- The passcode `TRANG-SEN-4729` was hidden inside a long Vietnamese text.
- The model was then asked to return the passcode.

**Result:** every run returned the correct passcode.

| Configuration | Prompt tokens | Prompt processing | Generation | Total time |
|---|---|---|---|---|
| Mixed, KV `q8_0` | 119,578 | 843 tok/s | 22.2 tok/s | 147 s |
| Mixed, KV `q8_0` | 254,006 | 584 tok/s | 16.7 tok/s | 437 s |
| Mixed, KV `q4_0` | 119,578 | 610 tok/s | 19.6 tok/s | 205 s |

GPU during the 120K prompt (KV `q8_0`):

| Metric | Value |
|---|---|
| Power (average / max) | 151 W / 177 W |
| SM utilization (average) | 98% |
| Memory bandwidth utilization (average) | 68% |

## 7. Throughput vs. context depth (`llama-bench`)

**Setup:** single stream, KV `q8_0`, Flash Attention on. All values are tok/s.

| Depth | Mixed `pp512` | Mixed `pp4096` | Mixed `tg128` | `Q4_K_M` `pp512` | `Q4_K_M` `pp4096` | `Q4_K_M` `tg128` |
|---|---|---|---|---|---|---|
| 0 | 2,299 | 2,227 | 37.6 | 2,232 | 2,090 | 50.6 |
| 8K | 2,004 | 1,956 | 36.2 | 1,923 | 1,846 | 48.2 |
| 32K | 1,439 | 1,434 | 33.0 | 1,413 | 1,404 | 42.6 |
| 128K | 686 | 691 | 24.4 | 680 | 683 | 29.3 |

**Observations**
- Both files process prompts at almost the same speed.
- `Q4_K_M` generates 20–35% faster because it is smaller (6.9 GiB vs 9.6 GiB).
- In exchange, `Q4_K_M` has lower precision in the tensors that the Mixed file keeps at `Q8_0`.

## 8. Vision (`mmproj`)

**Test:** a simple image with three colored regions, a prompt of about 120 tokens.

**Results**
- English prompt: all three colors and their positions were described correctly.
- Vietnamese prompt: all three colors were correct, but one position was wrong.

**Not yet tested:** math problems, formulas or diagrams in images. These need evaluation before the model is used on illustrated problems.

## 9. Recommended server command

```bash
llama-server \
  -m VME-1.0-Mixed-16GB-Q8_0-Q4_K_M.gguf \
  --mmproj mmproj-VME-1.0-bf16.gguf \
  --jinja --chat-template-file chatml.jinja -r "<|im_end|>" \
  -ngl 999 -fa on -c 262144 -np 12 --kv-unified -ctk q8_0 -ctv q8_0 \
  --cont-batching --no-context-shift --predict 8192 --metrics \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --host 127.0.0.1 --port 8095
```

**Variants**
- **Native training template (terminates on `<eos>`):** swap `--chat-template-file vme_prompt.jinja` (drop `-r "<|im_end|>"`).
- **Higher concurrency:** `-ctk q4_0 -ctv q4_0 -np 32`. This fits 32 slots in about 15.3 GB.
- **Faster generation:** swap in `VME-1.0-Q4_K_M.gguf` with `-np 24`. This uses about 14.7 GB.

## 10. Limitations and notes

1. **Not the reference execution.** `llama.cpp` runs a single pass over 48 layers, not the looped execution of the reference implementation. Compare output quality against the reference before production use.
2. **Shared context budget.** With `--kv-unified`, the combined context of all in-flight requests cannot exceed 262K tokens. When several long requests run at once, later ones wait.
3. **Long prompts take minutes.** At about 840 tok/s, a 120K-token prompt takes about 2.5 minutes before the first output token, and a 254K-token prompt about 7 minutes. Client timeouts must allow for this.
4. **Occasional trailing JSON.** Answers sometimes end with a JSON block (`final_answer`, `steps`, `rubric_score_max`, `pedagogical_hint`), which is an artifact of the Stage-1 consensus rubric format. Applications may want to strip it.
5. **Whole GPU required.** The recommended configuration uses 15.5 GB, so no other model can share a 16 GB card with it.

## 11. Suggested next steps (tracked for `VME-1.1`)

- [ ] Evaluate answer quality (math, literature, illustrated problems) between 1-pass GGUF and 2-pass reference implementation.
- [ ] Separate structured JSON rubric output from free-form tutoring mode in `VME-1.1` training data (and embed official `chat_template` into tokenizer/GGUF metadata).
- [ ] Fine-tune and evaluate the vision path (`mmproj`) on real Vietnamese exam images, charts, and geometry diagrams.
