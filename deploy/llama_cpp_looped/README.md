# Native `llama.cpp` VME 12-24-12 Looped Core Patch (`gemma4`)

Native C++ / GGML implementation of the VME-1.0 / VME-1.1 **12-24-12 Prelude–Core–Coda Looped Transformer** for Gemma-4 (`google/gemma-4-12B`) with **zero weight duplication**, **isolated Pass-1 / Pass-2 KV caches**, **exact `VMERMSNorm` transition bridge**, and **Zero-Init Residual Gate** (`h_core = h_pass1 + tanh(alpha) * (Core(VMERMSNorm(h_pass1)) - h_pass1)`).

100% backward compatible with standard Gemma-4 GGUFs: when `gemma4.vme.*` metadata keys are absent, `gemma4` runs identically to upstream `llama.cpp`.

## Files in This Directory

- `vme_looped_gemma4.patch` — Clean `git diff` against `llama.cpp` base commit `b3dceab` (13 files, `+281 / -100` lines).
- `export_vme_looped_gguf.py` — Streams any existing Gemma-4 GGUF (Q4_K_M, Mixed-16GB, Q8_0, BF16, F16) byte-for-byte in O(1) RAM (or invokes `convert_hf_to_gguf.py`) to inject:
  - `gemma4.vme.loop_start` (`uint32 = 12`)
  - `gemma4.vme.loop_end` (`uint32 = 36`)
  - `gemma4.vme.loop_alpha` (`float32`, e.g. `0.045`)
  - `vme.loop_norm.weight` (`1D F32 [3840]`, exact `VMERMSNorm` weight, no `+1` offset)
  - Optional `tokenizer.chat_template` (canonical VME-1.1 Gemma-4 Jinja2 template)
- `verify_looped_gguf_parity.py` — Live Metal/CUDA verification & benchmark suite producing `outputs/vme11_looped_gguf_parity.json`.

## Architecture & Engineering Notes

1. **Isolated Pass-1 / Pass-2 KV Cache (Zero Weight Duplication):**
   - Physical weights stay at `48` layers (`0..47`); virtual Pass-1 Core KV slots are allocated at `[48, 72)` (`n_layer_phys + (ip - loop_start)`), mirroring `_vme_pass1_core_cache` in `architecture/modeling_vme_loop.py`.
   - Pass 1 Core writes/reads `[48..71]`; Pass 2 Core reuses physical layer weights `12..35` and commits to canonical KV slots `[12..35]`, so any Coda KV-shared layers (`>= n_layer_kv_from_start`) automatically read Pass-2's final Core KV.
   - When `--vme-loops 1` or `LLAMA_VME_LOOPS=1` is selected, `create_memory()` filters out `[48..71]` so 1-pass mode uses zero extra KV memory and produces bit-exact logits matching unpatched GGUFs.
2. **Pass-2 `ffn_down` F32 Precision Guard (Metal / CUDA `mul_mm`):**
   - After `VMERMSNorm(h_pass1)`, Pass-2 GeGLU activations entering Core `ffn_down` can exceed FP16 max (`65504`, observed up to `~4.0e5`), which is exact in PyTorch `bfloat16`/`float32` and single-token `mul_mv`, but overflows to `NaN` in batched FP16-staged `kernel_mul_mm` (`n_tokens > 16`).
   - `gemma4.cpp` sets `ggml_prec_set_src(cur, GGML_PREC_F32, 1)` and `ggml_prec_set_acc(cur, GGML_PREC_F32)` on Pass-2 Core `ffn_down` ops only — keeping 1-pass and Pass-1 at full FP16 speed while eliminating batched Pass-2 NaN completely.

---

## 1. Apply Patch & Build

### macOS Apple Silicon (Metal)

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout b3dceab
git apply /path/to/VME-1.0/deploy/llama_cpp_looped/vme_looped_gemma4.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
cmake --build build --target llama-cli llama-server llama-perplexity llama-completion -j $(sysctl -n hw.ncpu)
```

### Linux NVIDIA CUDA (e.g. RTX 5060 Ti 16 GB, Blackwell `sm_120`)

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout b3dceab
git apply /path/to/VME-1.0/deploy/llama_cpp_looped/vme_looped_gemma4.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="89;120"
cmake --build build --target llama-cli llama-server llama-perplexity llama-completion -j $(nproc)
```

---

## 2. Export a VME Looped GGUF

Fast byte-for-byte injection into an existing quantized Gemma-4 GGUF (+16.6 KB total overhead):

```bash
python deploy/llama_cpp_looped/export_vme_looped_gguf.py \
  --input-gguf /path/to/VME-1.0-Q4_K_M.gguf \
  --vme-modules /path/to/vme_loop_modules.safetensors \
  --output-gguf /path/to/VME-1.0-Q4_K_M-Looped.gguf \
  --embed-vme11-chat-template
```

Or convert directly from a Hugging Face checkpoint directory:

```bash
python deploy/llama_cpp_looped/export_vme_looped_gguf.py \
  --from-hf /path/to/vme-1.0-bf16 \
  --llama-cpp-dir /path/to/llama.cpp \
  --outtype bf16 \
  --output-gguf /path/to/VME-1.0-bf16-Looped.gguf \
  --embed-vme11-chat-template
```

---

## 3. Run Inference (`--vme-loops` / `LLAMA_VME_LOOPS`)

Runtime pass control works in `llama-cli`, `llama-server`, `llama-completion`, and `llama-perplexity` via either `--vme-loops 1|2` or environment variable `LLAMA_VME_LOOPS=1|2` (defaults to `2` when VME loop metadata is present):

```bash
# OpenAI-compatible server (2-pass Looped Core, default)
./build/bin/llama-server \
  -m VME-1.0-Q4_K_M-Looped.gguf \
  --vme-loops 2 -ngl 99 -c 4096 --port 8080

# Fast 1-pass System-1 mode via environment variable
LLAMA_VME_LOOPS=1 ./build/bin/llama-cli \
  -m VME-1.0-Q4_K_M-Looped.gguf -ngl 99 -c 4096
```

---

## 4. Measured Apple M4 Metal Parity Results (`outputs/vme11_looped_gguf_parity.json`)

Measured live on **Apple M4 (16 GiB unified RAM, macOS Darwin 27.2.0 arm64, Metal `MTL0`)** using `VME-1.0-Q4_K_M-Looped.gguf` (`alpha = 0.045`, `tanh(alpha) = 0.044970`, `-ngl 99 -c 2048 -ub 512`):

| Check | Measured Result |
|---|---|
| Unpatched vs `--vme-loops 1` & `LLAMA_VME_LOOPS=1` | Exact text match (`true`), top-16 `max_abs_logprob_diff = 0.0` |
| Step-0 Zero-Init Identity (`--vme-loops 2`, `alpha=0.0`) | Exact text match (`true`), top-16 `max_abs_logprob_diff = 0.0` |
| Live 2-Pass Metal (`alpha=0.045`, 4 Vietnamese subjects + OpenAI chat) | `0` CJK chars, `false` repetition collapse, `max_abs_logprob_shift = 0.1575 – 0.3015` |
| Apple M4 Metal 1-Pass Speed (`mean`, 4 prompts) | `91.91 pp tok/s` \| `11.65 tg tok/s` |
| Apple M4 Metal 2-Pass Speed (`mean`, 4 prompts) | `59.42 pp tok/s` \| `7.97 tg tok/s` (`1.462x` tg ratio vs `1.500x` theoretical `72/48`) |
| Vietnamese GDPT-2018 Perplexity (`llama-perplexity`, 2 chunks × 512) | 1-pass `2.6098 ± 0.21392` vs 2-pass `2.6017 ± 0.21083` (`-0.0081` improvement) |
