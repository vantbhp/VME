"""Generic Looped Dense Wrapper (`10-20-10`) for `VME-LTF-Large-1.0` (Mistral/Magistral 24B, Apache-2.0).

Retrofits a 40-layer dense multimodal Transformer (such as `mistralai/Magistral-Small-2509` or
`mistralai/Mistral-Small-3.2-24B-Instruct-2506`) into a Test-Time Recurrent Depth Looped Dense model:
  Prelude (layers 0..9, 1 pass) -> Core (layers 10..29, up to 2 passes) -> Coda (layers 30..39, 1 pass)

Guarantees:
  1. Zero weight duplication (same 20 Core layers reused across passes).
  2. Zero-init residual gate (`loop_alpha = 0.0`) + `RMSNorm`:
       h_pass2 = h_pass1 + tanh(alpha) * (Core(RMSNorm(h_pass1)) - h_pass1)
     yielding exact Step-0 mathematical identity with non-zero gradient `d(tanh(alpha))/d(alpha)|_0 = 1`.
  3. Full compatibility with multimodal vision inputs (`pixel_values`, `image_sizes`) via forward hooks
     on the underlying `language_model.layers` (never duplicates or breaks the Vision Tower or projector).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

try:
    from transformers.cache_utils import DynamicCache as _HFDynamicCache
except Exception:  # pragma: no cover - fallback when transformers cache_utils is unavailable
    _HFDynamicCache = None


class _DictKVCache:
    """Lightweight fallback KV cache indexed by `layer_idx` when `DynamicCache` is unavailable."""

    def __init__(self) -> None:
        self.key_cache: dict[int, torch.Tensor] = {}
        self.value_cache: dict[int, torch.Tensor] = {}

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del cache_kwargs
        if layer_idx in self.key_cache:
            k = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            v = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        else:
            k = key_states
            v = value_states
        self.key_cache[layer_idx] = k
        self.value_cache[layer_idx] = v
        return k, v

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx not in self.key_cache:
            return 0
        return int(self.key_cache[layer_idx].shape[-2])


_CACHE_KWARG_KEYS = ("past_key_values", "past_key_value", "cache")


class _LoopedRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(orig_dtype)


@dataclass
class LoopedDenseConfig:
    base_model_id: str = "mistralai/Magistral-Small-2509"
    prelude_layers: int = 10
    core_layers: int = 20
    coda_layers: int = 10
    default_num_loops: int = 2
    alpha_init: float = 0.0
    rms_norm_eps: float = 1e-6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def from_json(cls, path: str | Path) -> "LoopedDenseConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def resolve_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer `layers` ModuleList inside Mistral3 / Llama / Gemma / PEFT models."""
    candidates = [
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "language_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("base_model", "model", "model", "language_model", "model", "layers"),
        ("base_model", "model", "model", "language_model", "layers"),
        ("base_model", "model", "language_model", "model", "layers"),
        ("base_model", "model", "language_model", "layers"),
        ("base_model", "model", "model", "layers"),
        ("base_model", "model", "layers"),
        ("layers",),
    ]
    for chain in candidates:
        cur: Any = model
        ok = True
        for attr in chain:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    # Fallback recursive search skipping vision towers/encoders
    best: nn.ModuleList | None = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and name.endswith("layers") and len(mod) > 0:
            low = name.lower()
            if any(v in low for v in ("vision", "visual", "image", "audio", "speech")):
                continue
            if best is None or len(mod) > len(best):
                best = mod
    if best is not None:
        return best
    raise AttributeError("Could not locate decoder `layers` ModuleList in model.")


def resolve_hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        tc = getattr(cfg, "text_config", cfg)
        if hasattr(tc, "hidden_size"):
            return int(tc.hidden_size)
    layers = resolve_decoder_layers(model)
    for p in layers[0].parameters():
        if p.ndim == 1:
            return int(p.shape[0])
    raise ValueError("Unable to infer hidden_size for LoopedDenseForConditionalGeneration.")


class LoopedDenseForConditionalGeneration(nn.Module):
    """Hook-based `Prelude -> Core^K -> Coda` Looped Dense wrapper preserving multimodal vision encoders."""

    def __init__(self, base_model: nn.Module, loop_config: LoopedDenseConfig) -> None:
        super().__init__()
        self.base_model = base_model
        self.loop_config = loop_config

        layers = resolve_decoder_layers(base_model)
        total = len(layers)
        expected = loop_config.prelude_layers + loop_config.core_layers + loop_config.coda_layers
        if total != expected:
            raise ValueError(
                f"Layer count mismatch: model has {total} layers, expected "
                f"{loop_config.prelude_layers}+{loop_config.core_layers}+{loop_config.coda_layers}={expected}."
            )
        self._core_start = loop_config.prelude_layers
        self._core_end = loop_config.prelude_layers + loop_config.core_layers  # exclusive

        hidden_size = resolve_hidden_size(base_model)
        try:
            base_dev = next(base_model.parameters()).device
        except StopIteration:
            base_dev = torch.device("cpu")
        self.loop_alpha = nn.Parameter(torch.tensor(float(loop_config.alpha_init), dtype=torch.float32, device=base_dev))
        self.loop_transition_norm = _LoopedRMSNorm(hidden_size, eps=loop_config.rms_norm_eps).to(device=base_dev)

        self._active_num_loops = int(loop_config.default_num_loops)
        self._active_use_cache: bool | None = None
        self._in_extra_pass = False
        self._captured_core_kwargs: dict[str, Any] = {}
        self._pass2_core_cache: Any = None
        self._extra_pass_caches: dict[int, Any] = {}
        self._hook_handles: list[Any] = []
        self._register_core_hooks(layers)

    @property
    def config(self) -> Any:
        return getattr(self.base_model, "config", None)

    @staticmethod
    def _extract_cache_arg(kwargs: dict[str, Any]) -> tuple[str | None, Any]:
        for key in _CACHE_KWARG_KEYS:
            if key in kwargs and kwargs[key] is not None:
                return key, kwargs[key]
        return None, None

    def _new_isolated_cache(self, p1_cache: Any) -> Any:
        if p1_cache is not None:
            if hasattr(p1_cache, "turboquant_key_bits"):
                from architecture.turboquant_kv_cache import TurboQuantDynamicCache

                cfg = getattr(p1_cache, "config", None)
                if cfg is None:
                    base_cfg = getattr(self.base_model, "config", None)
                    if base_cfg is not None:
                        cfg = getattr(base_cfg, "text_config", base_cfg)
                return TurboQuantDynamicCache(
                    config=cfg,
                    key_bits=int(p1_cache.turboquant_key_bits),
                    value_bits=int(p1_cache.turboquant_value_bits),
                    seed=int(getattr(p1_cache, "turboquant_seed", 2026)) + 50021,
                    use_triton=bool(getattr(p1_cache, "turboquant_use_triton", True)),
                )
            cache_cls = type(p1_cache)
            cfg = getattr(p1_cache, "config", None)
            if cfg is None:
                base_cfg = getattr(self.base_model, "config", None)
                if base_cfg is not None:
                    cfg = getattr(base_cfg, "text_config", base_cfg)
            if cfg is not None:
                try:
                    return cache_cls(config=cfg)
                except Exception:
                    pass
            try:
                return cache_cls()
            except Exception:
                pass
        if _HFDynamicCache is not None:
            try:
                return _HFDynamicCache()
            except Exception:
                pass
        return _DictKVCache()

    def reset_pass2_cache(self) -> None:
        self._pass2_core_cache = None
        self._extra_pass_caches.clear()

    def _remove_hooks(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()

    def reattach_hooks(self) -> None:
        self._remove_hooks()
        layers = resolve_decoder_layers(self.base_model)
        self._register_core_hooks(layers)

    def _register_core_hooks(self, layers: nn.ModuleList) -> None:
        # Capture layer call kwargs (attention_mask, position_embeddings, cache, etc.) at Core entry
        def _pre_core_hook(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if self._in_extra_pass:
                return
            self._captured_core_kwargs = dict(kwargs)

            hidden_states = args[0] if args else kwargs.get("hidden_states")
            _, p1_cache = self._extract_cache_arg(kwargs)
            cache_pos = kwargs.get("cache_position")

            is_prefill_seq = (
                isinstance(hidden_states, torch.Tensor)
                and hidden_states.ndim >= 2
                and hidden_states.shape[1] > 1
            )
            is_no_cache = p1_cache is None
            is_pos_zero = (
                isinstance(cache_pos, torch.Tensor)
                and cache_pos.numel() > 0
                and int(cache_pos.reshape(-1)[0].item()) == 0
            )
            is_core_cache_empty = False
            if p1_cache is not None and hasattr(p1_cache, "get_seq_length"):
                try:
                    is_core_cache_empty = int(p1_cache.get_seq_length(self._core_start)) == 0
                except Exception:
                    is_core_cache_empty = False

            if is_prefill_seq or is_no_cache or is_pos_zero or is_core_cache_empty:
                self.reset_pass2_cache()

        # After the final Core layer finishes Pass 1, execute Pass 2..K over the exact same Core layers
        def _post_core_hook(_module: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
            if self._in_extra_pass or self._active_num_loops <= 1:
                return output

            is_tuple = isinstance(output, tuple)
            h_pass1 = output[0] if is_tuple else output
            rest = output[1:] if is_tuple else ()

            cur_layers = resolve_decoder_layers(self.base_model)
            captured = self._captured_core_kwargs
            cache_key, p1_cache = self._extract_cache_arg(captured)
            use_cache_raw = captured.get("use_cache", self._active_use_cache)
            use_cache_enabled = (p1_cache is not None) and (
                True if use_cache_raw is None else bool(use_cache_raw)
            )

            if self.loop_transition_norm.weight.device != h_pass1.device:
                self.loop_transition_norm = self.loop_transition_norm.to(device=h_pass1.device)
            self._in_extra_pass = True
            try:
                h_cur = h_pass1
                gate = torch.tanh(self.loop_alpha).to(dtype=h_pass1.dtype, device=h_pass1.device)
                for extra_idx in range(self._active_num_loops - 1):
                    pass_kwargs = dict(captured)
                    for ck in _CACHE_KWARG_KEYS:
                        pass_kwargs.pop(ck, None)

                    if use_cache_enabled and cache_key is not None:
                        if extra_idx == 0:
                            if self._pass2_core_cache is None:
                                self._pass2_core_cache = self._new_isolated_cache(p1_cache)
                            loop_cache = self._pass2_core_cache
                        else:
                            if extra_idx not in self._extra_pass_caches:
                                self._extra_pass_caches[extra_idx] = self._new_isolated_cache(p1_cache)
                            loop_cache = self._extra_pass_caches[extra_idx]
                        pass_kwargs[cache_key] = loop_cache
                        pass_kwargs["use_cache"] = True
                    elif "use_cache" in pass_kwargs:
                        pass_kwargs["use_cache"] = False

                    h_norm = self.loop_transition_norm(h_cur)
                    h_loop = h_norm
                    for layer_idx in range(self._core_start, self._core_end):
                        layer_out = cur_layers[layer_idx](h_loop, **pass_kwargs)
                        h_loop = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                    h_cur = h_cur + gate * (h_loop - h_cur)
            finally:
                self._in_extra_pass = False

            return (h_cur, *rest) if is_tuple else h_cur

        h1 = layers[self._core_start].register_forward_pre_hook(_pre_core_hook, with_kwargs=True)
        h2 = layers[self._core_end - 1].register_forward_hook(_post_core_hook)
        self._hook_handles.extend([h1, h2])

    def configure_trainable_parameters(self, mode: str) -> dict[str, int]:
        for p in self.parameters():
            p.requires_grad = False
        self.loop_alpha.requires_grad = True
        for p in self.loop_transition_norm.parameters():
            p.requires_grad = True

        if mode == "gate_warmup":
            pass
        elif mode == "core_full":
            layers = resolve_decoder_layers(self.base_model)
            for idx in range(self._core_start, self._core_end):
                for p in layers[idx].parameters():
                    p.requires_grad = True
        elif mode == "all":
            for p in self.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unsupported trainable mode: {mode}")

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_params": total, "trainable_params": trainable}

    def forward(self, *args: Any, num_loops: int | None = None, **kwargs: Any) -> Any:
        prev_loops = self._active_num_loops
        prev_use_cache = self._active_use_cache
        self._active_num_loops = int(self.loop_config.default_num_loops if num_loops is None else num_loops)
        self._active_use_cache = kwargs.get("use_cache", None)
        try:
            return self.base_model(*args, **kwargs)
        finally:
            self._active_num_loops = prev_loops
            self._active_use_cache = prev_use_cache
            self._captured_core_kwargs = {}

    def generate(
        self,
        *args: Any,
        num_loops: int | None = None,
        use_turboquant: bool = False,
        turboquant_key_bits: int = 3,
        turboquant_value_bits: int = 3,
        turboquant_use_triton: bool = True,
        **kwargs: Any,
    ) -> Any:
        prev_loops = self._active_num_loops
        prev_use_cache = self._active_use_cache
        self._active_num_loops = int(self.loop_config.default_num_loops if num_loops is None else num_loops)
        self._active_use_cache = kwargs.get("use_cache", True)
        self.reset_pass2_cache()
        if use_turboquant and "past_key_values" not in kwargs and "cache" not in kwargs:
            from architecture.turboquant_kv_cache import TurboQuantDynamicCache

            base_cfg = getattr(self.base_model, "config", None)
            cfg = getattr(base_cfg, "text_config", base_cfg) if base_cfg is not None else None
            kwargs["past_key_values"] = TurboQuantDynamicCache(
                config=cfg,
                key_bits=turboquant_key_bits,
                value_bits=turboquant_value_bits,
                use_triton=turboquant_use_triton,
            )
        try:
            return self.base_model.generate(*args, **kwargs)
        finally:
            self._active_num_loops = prev_loops
            self._active_use_cache = prev_use_cache
            self.reset_pass2_cache()
            self._captured_core_kwargs = {}

    def save_looped_checkpoint(self, save_dir: str | Path) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.loop_config.save_json(out / "vme_looped_dense_config.json")
        torch.save(
            {
                "loop_alpha": self.loop_alpha.detach().cpu(),
                "loop_transition_norm": self.loop_transition_norm.state_dict(),
            },
            out / "vme_loop_modules.pt",
        )
        if hasattr(self.base_model, "save_pretrained"):
            self.base_model.save_pretrained(out)
        return out

    def merge_and_export_standard_hf(
        self,
        save_dir: str | Path,
        processor: Any | None = None,
    ) -> Path:
        """Merge PEFT LoRA weights cleanly into standard HF BF16 weights + export loop modules."""
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        if hasattr(self.base_model, "merge_and_unload"):
            self._remove_hooks()
            merged = self.base_model.merge_and_unload()
            self.base_model = merged
            self.reattach_hooks()
        if hasattr(self.base_model, "save_pretrained"):
            self.base_model.save_pretrained(out)
        self.loop_config.save_json(out / "vme_looped_dense_config.json")
        torch.save(
            {
                "loop_alpha": self.loop_alpha.detach().cpu(),
                "loop_transition_norm": self.loop_transition_norm.state_dict(),
            },
            out / "vme_loop_modules.pt",
        )
        if processor is not None and hasattr(processor, "save_pretrained"):
            processor.save_pretrained(out)
        return out

    def load_loop_modules(self, ckpt_dir: str | Path) -> None:
        state = torch.load(Path(ckpt_dir) / "vme_loop_modules.pt", map_location="cpu", weights_only=True)
        self.loop_alpha.data.copy_(state["loop_alpha"].to(self.loop_alpha.device, dtype=self.loop_alpha.dtype))
        self.loop_transition_norm.load_state_dict(state["loop_transition_norm"])
