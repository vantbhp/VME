# Native `llama.cpp` Unified VME Looped Core Patch (`gemma4` + `mistral3`)

Unified native C++ / GGML implementation of the VME **Prelude–Core–Coda Looped Transformer** inside a single `llama.cpp` binary for BOTH:

- **`gemma4`** — VME-1.0 / VME-1.1 **12-24-12 Looped Core** (`google/gemma-4-12B`, 48 physical layers -> 72 effective layers)
- **`mistral3`** — VME-LTF-Large-1.0 **10-20-10 Looped Dense** (`mistralai/Magistral-Small-2509` / `Mistral-Small-3.2-24B`, 40 physical layers -> 60 effective layers)

Both architectures share:
- **Zero weight duplication** (physical Core weights reused across Pass 1 and Pass 2)
- **Isolated Pass-1 / Pass-2 KV caches** (virtual Pass-1 KV slots at `[n_layer_phys, n_layer_phys + n_core)`, zero extra KV memory when `--vme-loops 1` / `LLAMA_VME_LOOPS=1`)
- **Exact `VMERMSNorm` transition bridge** (`vme.loop_norm.weight`, 1D F32 `[n_embd]`, no `+1` offset)
- **Zero-Init Residual Gate** (`h_core = h_pass1 + tanh(alpha) * (Core(VMERMSNorm(h_pass1)) - h_pass1)`)
- **Pass-2 `ffn_down` FP32 precision guard** (`GGML_PREC_F32` src1/acc on Pass-2 Core `ffn_down` matmuls to prevent batched Metal/CUDA FP16 overflow)
- **100% backward compatibility** with standard unpatched `gemma4` and `mistral3` GGUFs when `{arch}.vme.*` metadata keys are absent

## Files in This Directory

- `vme_looped_unified.patch` — Unified `git diff` against `llama.cpp` base commit `b3dceab` supporting BOTH `gemma4` and `mistral3` (14 files, `+451 / -145` lines).
- `vme_looped_gemma4.patch` — Legacy Gemma-4-only patch retained for historical reference (13 files, `+281 / -100` lines).
- `export_vme_looped_gguf.py` — Streams any existing `gemma4` or `mistral3` GGUF (Q4_K_M, Mixed-16GB, Q8_0, BF16, F16) byte-for-byte in O(1) RAM (or invokes `convert_hf_to_gguf.py`), auto-detecting `general.architecture` (`--arch auto|gemma4|mistral3`) and loading trained loop weights from either `vme_loop_modules.safetensors` or PyTorch `vme_loop_modules.pt`:
  - `{arch}.vme.loop_start` (`uint32`; default `12` for `gemma4`, `10` for `mistral3`)
  - `{arch}.vme.loop_end` (`uint32`; default `36` for `gemma4`, `30` for `mistral3`)
  - `{arch}.vme.loop_alpha` (`float32`, trained scalar gate alpha)
  - `vme.loop_norm.weight` (`1D F32 [n_embd]`, exact `VMERMSNorm` weight, no `+1` offset)
  - Optional `tokenizer.chat_template` (`--embed-vme11-chat-template` for `gemma4`, or `--chat-template` / `--chat-template-file` for any architecture)
- `verify_looped_gguf_parity.py` — Live Metal/CUDA verification & benchmark suite supporting both `gemma4` and `mistral3` GGUFs (`--arch auto|gemma4|mistral3`).

## Architecture & Engineering Notes

1. **Isolated Pass-1 / Pass-2 KV Cache (Zero Weight Duplication):**
   - `gemma4`: Physical weights stay at `48` layers (`0..47`); virtual Pass-1 Core KV slots are allocated at `[48, 72)` (`n_layer_phys + (ip - loop_start)`), mirroring `_vme_pass1_core_cache` in `architecture/modeling_vme_loop.py`. Coda KV-shared layers (`>= n_layer_kv_from_start`) automatically read Pass-2's canonical Core KV.
   - `mistral3`: Physical weights stay at `40` layers (`0..39`); virtual Pass-1 Core KV slots are allocated at `[40, 60)` (`n_layer_phys + (ip - loop_start)`), mirroring the `10-20-10` Prelude–Core–Coda structure in `architecture/looped_dense_mistral.py`.
   - When `--vme-loops 1` or `LLAMA_VME_LOOPS=1` is selected, `llama_model::create_memory()` filters out `[n_layer_phys, n_layer_phys + n_core)` so 1-pass mode uses zero extra KV memory and produces bit-exact logits matching unpatched GGUFs.
2. **Pass-2 `ffn_down` F32 Precision Guard (Metal / CUDA `mul_mm`):**
   - After `VMERMSNorm(h_pass1)`, Pass-2 activations entering Core `ffn_down` can exceed FP16 max (`65504`, observed up to `~4.0e5` on Gemma-4), which is exact in PyTorch `bfloat16`/`float32` and single-token `mul_mv`, but overflows to `NaN` in batched FP16-staged `kernel_mul_mm` (`n_tokens > 16`).
   - Both `src/models/gemma4.cpp` and `src/models/mistral3.cpp` set `ggml_prec_set_src(..., GGML_PREC_F32, 1)` and `ggml_prec_set_acc(..., GGML_PREC_F32)` on Pass-2 Core `ffn_down` matmuls only — keeping 1-pass and Pass-1 at full FP16 speed while eliminating batched Pass-2 NaN completely.
3. **Graph Node Budget (`graph_nodes_per_tensor()`):**
   - Both `llama_model_gemma4` and `llama_model_mistral3` override `graph_nodes_per_tensor()` to return `24` when VME loop metadata is active (vs default `8`) to accommodate the 2-pass looped Core compute graph without duplicating tensors.

---

## 1. Apply Unified Patch & Build

### macOS Apple Silicon (Metal)

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout b3dceab
git apply /path/to/VME-1.0/deploy/llama_cpp_looped/vme_looped_unified.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
cmake --build build --target llama-cli llama-server llama-perplexity llama-completion -j $(sysctl -n hw.ncpu)
```

### Linux NVIDIA CUDA (e.g. RTX 5060 Ti 16 GB, Blackwell `sm_120`)

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout b3dceab
git apply /path/to/VME-1.0/deploy/llama_cpp_looped/vme_looped_unified.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="89;120"
cmake --build build --target llama-cli llama-server llama-perplexity llama-completion -j $(nproc)
```

---

## 2. Export a VME Looped GGUF (`gemma4` or `mistral3`)

### Gemma-4 (`12-24-12`, `.safetensors`)

```bash
python deploy/llama_cpp_looped/export_vme_looped_gguf.py \
  --input-gguf /path/to/VME-1.0-Q4_K_M.gguf \
  --vme-modules /path/to/vme_loop_modules.safetensors \
  --output-gguf /path/to/VME-1.0-Q4_K_M-Looped.gguf \
  --arch auto \
  --embed-vme11-chat-template
```

### Mistral-3 / Magistral-24B (`10-20-10`, `.pt` or `.safetensors`)

```bash
python deploy/llama_cpp_looped/export_vme_looped_gguf.py \
  --input-gguf /path/to/Magistral-Small-2509-Q4_K_M.gguf \
  --vme-modules /path/to/vme_loop_modules.pt \
  --output-gguf /path/to/VME-LTF-Large-1.0-Q4_K_M-Looped.gguf \
  --arch mistral3
```

Or convert directly from a Hugging Face checkpoint directory (works for both `gemma4` and `mistral3`):

```bash
python deploy/llama_cpp_looped/export_vme_looped_gguf.py \
  --from-hf /path/to/hf-checkpoint \
  --llama-cpp-dir /path/to/llama.cpp \
  --outtype bf16 \
  --output-gguf /path/to/model-bf16-Looped.gguf \
  --arch auto
```

---

## 3. Run Inference (`--vme-loops` / `LLAMA_VME_LOOPS`)

Runtime pass control works identically for both `gemma4` and `mistral3` across `llama-cli`, `llama-server`, `llama-completion`, and `llama-perplexity` via either `--vme-loops 1|2` or `LLAMA_VME_LOOPS=1|2` (defaults to `2` when `{arch}.vme.*` metadata is present):

```bash
# OpenAI-compatible server (2-pass Looped Core, default)
./build/bin/llama-server \
  -m VME-LTF-Large-1.0-Q4_K_M-Looped.gguf \
  --vme-loops 2 -ngl 99 -c 4096 --port 8080

# Fast 1-pass System-1 mode via environment variable (zero extra KV memory)
LLAMA_VME_LOOPS=1 ./build/bin/llama-cli \
  -m VME-1.0-Q4_K_M-Looped.gguf -ngl 99 -c 4096
```

---

## 4. Measured Parity & Verification Results

### Gemma-4 (`VME-1.0-Q4_K_M-Looped.gguf`, `outputs/vme11_looped_gguf_parity.json`)

Measured live on **Apple M4 (16 GiB unified RAM, macOS Darwin 27.2.0 arm64, Metal `MTL0`)** (`alpha = 0.045`, `tanh(alpha) = 0.044970`, `-ngl 99 -c 2048 -ub 512`):

| Check | Measured Result |
|---|---|
| Unpatched vs `--vme-loops 1` & `LLAMA_VME_LOOPS=1` | Exact text match (`true`), top-16 `max_abs_logprob_diff = 0.0` |
| Step-0 Zero-Init Identity (`--vme-loops 2`, `alpha=0.0`) | Exact text match (`true`), top-16 `max_abs_logprob_diff = 0.0` |
| Live 2-Pass Metal (`alpha=0.045`, 4 Vietnamese subjects + OpenAI chat) | `0` CJK chars, `false` repetition collapse, `max_abs_logprob_shift = 0.1575 – 0.3015` |
| Apple M4 Metal 1-Pass Speed (`mean`, 4 prompts) | `91.91 pp tok/s` \| `11.65 tg tok/s` |
| Apple M4 Metal 2-Pass Speed (`mean`, 4 prompts) | `59.42 pp tok/s` \| `7.97 tg tok/s` (`1.462x` tg ratio vs `1.500x` theoretical `72/48`) |
| Vietnamese GDPT-2018 Perplexity (`llama-perplexity`, 2 chunks × 512) | 1-pass `2.6098 ± 0.21392` vs 2-pass `2.6017 ± 0.21083` (`-0.0081` improvement) |

### Mistral-3 (`mistral3` Synthetic 4-Layer `1-2-1` Metal Smoke Test)

Measured live on the unified Metal `llama-server` binary (`-ngl 99`) using a 4-layer `mistral3` GGUF injected from `vme_loop_modules.pt` (`loop_start = 1`, `loop_end = 3`, `alpha = 0.5`):

| Check | Measured Result |
|---|---|
| Unpatched vs `--vme-loops 1` & `LLAMA_VME_LOOPS=1` | Exact text match (`true`), top-16 `max_abs_logprob_diff = 0.0` |
| Step-0 Zero-Init Identity (`--vme-loops 2 --override-kv mistral3.vme.loop_alpha=float:0.0`) | Exact text match (`true`), top-16 `max_abs_logprob_diff = 0.0` |
| Live 2-Pass Metal (`--vme-loops 2` vs `LLAMA_VME_LOOPS=2`, `alpha = 0.5`) | CLI vs env exact match (`max_abs_logprob_diff = 0.0`); 2-pass vs 1-pass shift `max_abs_logprob_diff = 0.472792` |

> Real 24B `Magistral-Small-2509` / `VME-LTF-Large-1.0` GGUF parity measurements will be recorded via `verify_looped_gguf_parity.py --arch mistral3` once the 24B GGUF checkpoint is exported.
