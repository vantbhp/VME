"""Hugging Face `auto_map` (`trust_remote_code=True`) Looped Transformer Wrapper for VME-1.0.

Standalone-friendly wrapper `Gemma4LoopForConditionalGeneration` (compatible with
`VME1LoopForConditionalGeneration` in `architecture/modeling_vme_loop.py`) designed
for Hugging Face Hub distribution (`vantbhp/VME-1.0`).

Architecture (12-24-12 Looped Multimodal Transformer):
  - Prelude: bottom layers (1 pass)
  - Core: middle layers (1 or 2 passes) with Zero-Init Residual Gate (`alpha = 0.0`):
      h_pass2 = h_pass1 + tanh(alpha) * (Core(RMSNorm(h_pass1)) - h_pass1)
  - Coda: top layers including Shared KV Cache tail (1 pass)

Key invariants:
  1. `inspect_gemma4_layout(..., auto_avoid_shared_kv=...)` inspects `config.json`
     (`layer_types` & Shared KV Cache tail) so Core never crosses into Shared KV layers.
  2. Zero-Init Residual Gate (`alpha = 0.0`) ensures Step-0 mathematical identity
     (`abs_loss_diff == 0.0`) while preserving `d(tanh(alpha))/d(alpha)|_0 = 1` (`alpha_grad > 0`).
  3. Last-Pass-Only KV Cache ensures intermediate Core passes use an ephemeral
     read-only view so KV sequence length never bloats across loops.
  4. Adaptive Depth Gate routes only the hardest ~25-30% queries to Pass 2.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig, PreTrainedModel
    from transformers.modeling_outputs import CausalLMOutputWithPast

    _HAS_TRANSFORMERS = True
except ImportError:  # pragma: no cover - lightweight offline fallback
    _HAS_TRANSFORMERS = False

    class PretrainedConfig:  # type: ignore[no-redef]
        model_type = "gemma4_loop"

        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

        def to_dict(self) -> dict[str, Any]:
            return copy.deepcopy(self.__dict__)

    class PreTrainedModel(nn.Module):  # type: ignore[no-redef]
        def __init__(self, config: Any) -> None:
            super().__init__()
            self.config = config

    @dataclass
    class CausalLMOutputWithPast:  # type: ignore[no-redef]
        loss: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        past_key_values: Any = None
        hidden_states: tuple[torch.Tensor, ...] | None = None
        attentions: tuple[torch.Tensor, ...] | None = None


@dataclass
class Gemma4LoopOutput:
    """Extended output carrying loop diagnostics alongside standard CausalLM fields."""

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    past_key_values: Any = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None
    pass1_hidden_state: torch.Tensor | None = None
    pass2_hidden_state: torch.Tensor | None = None
    gate_logits: torch.Tensor | None = None
    gate_probs: torch.Tensor | None = None
    routed_to_pass2: torch.Tensor | None = None
    effective_loops: int = 1


@dataclass
class LayerLayoutReport:
    """Result of dynamic Gemma-4 config inspection for Prelude-Core-Coda partitioning."""

    num_hidden_layers: int
    prelude_range: tuple[int, int]
    core_range: tuple[int, int]
    coda_range: tuple[int, int]
    shared_kv_start_idx: int
    num_kv_shared_layers: int
    core_respects_shared_kv_boundary: bool
    layer_types: list[str]
    prelude_layer_types: dict[str, int]
    core_layer_types: dict[str, int]
    coda_layer_types: dict[str, int]
    auto_adjusted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Gemma4LoopConfig(PretrainedConfig):
    """Hugging Face `PretrainedConfig` for `Gemma4LoopForConditionalGeneration` (`auto_map`)."""

    model_type = "gemma4_loop"

    def __init__(
        self,
        base_model_id: str = "google/gemma-4-12B",
        forbid_instruct_base: bool = True,
        prelude_layers: int = 12,
        core_layers: int = 24,
        coda_layers: int = 12,
        max_loops: int = 2,
        default_num_loops: int = 2,
        alpha_init: float = 0.0,
        rms_norm_eps: float = 1e-6,
        enforce_shared_kv_boundary: bool = True,
        auto_avoid_shared_kv: bool = True,
        adaptive_gate_enabled: bool = False,
        gate_threshold: float = 0.5,
        gate_hidden_ratio: float = 0.25,
        gate_dropout: float = 0.1,
        gate_pooling: Literal["last_token", "mean"] = "last_token",
        base_config: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.base_model_id = base_model_id
        self.forbid_instruct_base = forbid_instruct_base
        self.prelude_layers = int(prelude_layers)
        self.core_layers = int(core_layers)
        self.coda_layers = int(coda_layers)
        self.max_loops = int(max_loops)
        self.default_num_loops = int(default_num_loops)
        self.alpha_init = float(alpha_init)
        self.rms_norm_eps = float(rms_norm_eps)
        self.enforce_shared_kv_boundary = bool(enforce_shared_kv_boundary)
        self.auto_avoid_shared_kv = bool(auto_avoid_shared_kv)
        self.adaptive_gate_enabled = bool(adaptive_gate_enabled)
        self.gate_threshold = float(gate_threshold)
        self.gate_hidden_ratio = float(gate_hidden_ratio)
        self.gate_dropout = float(gate_dropout)
        self.gate_pooling = gate_pooling
        self.base_config = dict(base_config) if base_config is not None else {}
        self.extra = dict(extra) if extra is not None else {}

        if "auto_map" not in kwargs:
            kwargs["auto_map"] = {
                "AutoConfig": "modeling_gemma4_loop.Gemma4LoopConfig",
                "AutoModelForCausalLM": "modeling_gemma4_loop.Gemma4LoopForConditionalGeneration",
                "AutoModelForImageTextToText": "modeling_gemma4_loop.Gemma4LoopForConditionalGeneration",
            }
        super().__init__(**kwargs)

        # Mirror essential text fields at top level so HF utilities can inspect them easily
        text_cfg = _get_text_config(self.base_config) if self.base_config else {}
        if text_cfg:
            for attr in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads"):
                if attr in text_cfg and not hasattr(self, attr):
                    setattr(self, attr, text_cfg[attr])

    def validate_base_model_id(self) -> None:
        if not self.forbid_instruct_base:
            return
        lowered = self.base_model_id.lower().rstrip("/")
        forbidden_suffixes = ("-it", "_it", "-instruct", "_instruct")
        if any(lowered.endswith(suf) for suf in forbidden_suffixes):
            raise ValueError(
                f"Forbidden base checkpoint '{self.base_model_id}': VME-1.0 MUST start from "
                "Base `google/gemma-4-12B` (never `-it` / `-instruct`)."
            )

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return out_path

    @classmethod
    def from_json(cls, path: str | Path) -> "Gemma4LoopConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)


def _get_text_config(config: Any) -> Any:
    if isinstance(config, dict):
        if "text_config" in config and isinstance(config["text_config"], dict):
            return config["text_config"]
        if "base_config" in config and isinstance(config["base_config"], dict):
            return _get_text_config(config["base_config"])
        return config
    if hasattr(config, "text_config") and getattr(config, "text_config") is not None:
        return getattr(config, "text_config")
    if hasattr(config, "base_config") and getattr(config, "base_config"):
        return _get_text_config(getattr(config, "base_config"))
    return config


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _count_types(types: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in types:
        counts[t] = counts.get(t, 0) + 1
    return counts


def inspect_gemma4_layout(
    config: Any,
    prelude_layers: int = 12,
    core_layers: int = 24,
    coda_layers: int = 12,
    enforce_shared_kv_boundary: bool = True,
    auto_avoid_shared_kv: bool = False,
) -> LayerLayoutReport:
    """Inspect Gemma-4 `config.json` (`layer_types` & Shared KV Cache tail).

    When `auto_avoid_shared_kv=True` and the requested Core range crosses into the
    Shared KV Cache tail (`shared_kv_start_idx`), Core is automatically clamped to end
    at `shared_kv_start_idx` and the Shared KV tail is assigned to Coda.
    """
    text_cfg = _get_text_config(config)
    num_layers = int(_cfg_get(text_cfg, "num_hidden_layers", 0) or 0)
    if num_layers <= 0:
        raise ValueError("Unable to determine `num_hidden_layers` from model config.")

    raw_layer_types = _cfg_get(text_cfg, "layer_types", None)
    if raw_layer_types is None:
        pattern = int(_cfg_get(text_cfg, "sliding_window_pattern", 6) or 6)
        layer_types = [
            "full_attention" if (i + 1) % pattern == 0 else "sliding_attention"
            for i in range(num_layers)
        ]
    else:
        layer_types = [str(t) for t in raw_layer_types]
        if len(layer_types) != num_layers:
            raise ValueError(
                f"Length of `layer_types` ({len(layer_types)}) != `num_hidden_layers` ({num_layers})."
            )

    num_kv_shared = _cfg_get(text_cfg, "num_kv_shared_layers", None)
    shared_kv_start_explicit = _cfg_get(text_cfg, "shared_kv_layer_start", None)
    shared_kv_indices = _cfg_get(text_cfg, "kv_shared_layer_indices", None)
    layer_type_shared_indices = [
        idx for idx, lt in enumerate(layer_types) if "shared" in lt.lower()
    ]

    if shared_kv_start_explicit is not None:
        shared_kv_start_idx = int(shared_kv_start_explicit)
        num_kv_shared_resolved = max(0, num_layers - shared_kv_start_idx)
    elif shared_kv_indices:
        shared_kv_start_idx = min(int(i) for i in shared_kv_indices)
        num_kv_shared_resolved = len(shared_kv_indices)
    elif num_kv_shared is not None and int(num_kv_shared) > 0:
        num_kv_shared_resolved = int(num_kv_shared)
        shared_kv_start_idx = num_layers - num_kv_shared_resolved
    elif layer_type_shared_indices:
        shared_kv_start_idx = min(layer_type_shared_indices)
        num_kv_shared_resolved = len(layer_type_shared_indices)
    else:
        shared_kv_start_idx = num_layers
        num_kv_shared_resolved = 0

    total_requested = prelude_layers + core_layers + coda_layers
    if total_requested != num_layers and not auto_avoid_shared_kv:
        raise ValueError(
            f"Layer partition ({prelude_layers}-{core_layers}-{coda_layers} = {total_requested}) "
            f"does not match model `num_hidden_layers` ({num_layers})."
        )

    auto_adjusted = False
    eff_prelude = prelude_layers
    eff_core = core_layers
    eff_coda = coda_layers

    if auto_avoid_shared_kv:
        # Ensure total == num_layers and Core never overlaps Shared KV tail
        max_core_end = shared_kv_start_idx
        if eff_prelude >= max_core_end:
            eff_prelude = max(1, max_core_end // 3)
        if total_requested != num_layers or (eff_prelude + eff_core) > max_core_end:
            eff_coda = max(eff_coda, num_layers - max_core_end)
            eff_core = num_layers - eff_prelude - eff_coda
            if eff_core <= 0:
                eff_prelude = max(1, max_core_end // 4)
                eff_core = max_core_end - eff_prelude
                eff_coda = num_layers - max_core_end
            auto_adjusted = (
                eff_prelude != prelude_layers
                or eff_core != core_layers
                or eff_coda != coda_layers
            )

    if eff_prelude + eff_core + eff_coda != num_layers or eff_core <= 0:
        raise ValueError(
            f"Invalid layer partition ({eff_prelude}-{eff_core}-{eff_coda}) for "
            f"num_hidden_layers={num_layers}, shared_kv_start_idx={shared_kv_start_idx}."
        )

    prelude_range = (0, eff_prelude)
    core_range = (eff_prelude, eff_prelude + eff_core)
    coda_range = (eff_prelude + eff_core, num_layers)

    core_respects_boundary = core_range[1] <= shared_kv_start_idx
    if enforce_shared_kv_boundary and not core_respects_boundary:
        raise ValueError(
            f"Core block {core_range} cuts across the Shared KV Cache region starting at "
            f"layer {shared_kv_start_idx} (num_kv_shared_layers={num_kv_shared_resolved})."
        )

    return LayerLayoutReport(
        num_hidden_layers=num_layers,
        prelude_range=prelude_range,
        core_range=core_range,
        coda_range=coda_range,
        shared_kv_start_idx=shared_kv_start_idx,
        num_kv_shared_layers=num_kv_shared_resolved,
        core_respects_shared_kv_boundary=core_respects_boundary,
        layer_types=layer_types,
        prelude_layer_types=_count_types(layer_types[prelude_range[0] : prelude_range[1]]),
        core_layer_types=_count_types(layer_types[core_range[0] : core_range[1]]),
        coda_layer_types=_count_types(layer_types[coda_range[0] : coda_range[1]]),
        auto_adjusted=auto_adjusted,
    )


class VMERMSNorm(nn.Module):
    """Exact RMSNorm used on the Pass 1 -> Pass 2 Core transition bridge."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (x * self.weight.to(torch.float32)).to(input_dtype)


class AdaptiveDepthGate(nn.Module):
    """Lightweight System 1 / System 2 router operating on Pass 1 hidden states."""

    def __init__(
        self,
        hidden_size: int,
        hidden_ratio: float = 0.25,
        dropout: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        bottleneck = max(64, int(hidden_size * hidden_ratio))
        self.norm = VMERMSNorm(hidden_size, eps=eps)
        self.fc1 = nn.Linear(hidden_size, bottleneck)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(bottleneck, 1)

    @staticmethod
    def pool_hidden(
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pooling: Literal["last_token", "mean"] = "last_token",
    ) -> torch.Tensor:
        if hidden_states.ndim == 2:
            return hidden_states
        if attention_mask is None or attention_mask.ndim == 4:
            return hidden_states.mean(dim=1) if pooling == "mean" else hidden_states[:, -1, :]
        mask = attention_mask.to(dtype=hidden_states.dtype)
        if pooling == "mean":
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            return (hidden_states * mask.unsqueeze(-1)).sum(dim=1) / denom
        lengths = mask.long().sum(dim=1).clamp_min(1) - 1
        batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
        return hidden_states[batch_idx, lengths]

    def forward(
        self,
        pass1_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pooling: Literal["last_token", "mean"] = "last_token",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.pool_hidden(pass1_hidden_states, attention_mask=attention_mask, pooling=pooling)
        normed = self.norm(pooled)
        x = self.drop(self.act(self.fc1(normed)))
        logits = self.fc2(x).squeeze(-1)
        probs = torch.sigmoid(logits)
        return logits, probs


class LastPassOnlyKVCache:
    """Last-pass-only KV cache ensuring intermediate loop passes never bloat memory."""

    def __init__(
        self,
        key_cache: list[torch.Tensor] | None = None,
        value_cache: list[torch.Tensor] | None = None,
    ) -> None:
        self.key_cache: list[torch.Tensor] = list(key_cache) if key_cache is not None else []
        self.value_cache: list[torch.Tensor] = list(value_cache) if value_cache is not None else []

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(torch.empty(0, device=key_states.device, dtype=key_states.dtype))
            self.value_cache.append(torch.empty(0, device=value_states.device, dtype=value_states.dtype))

        if self.key_cache[layer_idx].numel() == 0:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.key_cache) or self.key_cache[layer_idx].numel() == 0:
            return 0
        return int(self.key_cache[layer_idx].shape[-2])

    def __len__(self) -> int:
        return len(self.key_cache)

    def __getitem__(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def fork_ephemeral(self) -> "LastPassOnlyKVCache":
        return LastPassOnlyKVCache(key_cache=list(self.key_cache), value_cache=list(self.value_cache))


class EphemeralHFCacheProxy:
    """Non-mutating proxy around a Hugging Face `Cache` for intermediate Core passes."""

    def __init__(self, base_cache: Any) -> None:
        self._base_cache = base_cache
        self._scratch: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_prefix_kv(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if hasattr(self._base_cache, "key_cache") and hasattr(self._base_cache, "value_cache"):
            if layer_idx < len(self._base_cache.key_cache):
                k = self._base_cache.key_cache[layer_idx]
                v = self._base_cache.value_cache[layer_idx]
                if k is not None and k.numel() > 0:
                    return k, v
        elif hasattr(self._base_cache, "layers") and layer_idx < len(self._base_cache.layers):
            layer_obj = self._base_cache.layers[layer_idx]
            k = getattr(layer_obj, "keys", None)
            v = getattr(layer_obj, "values", None)
            if k is not None and k.numel() > 0:
                return k, v
        return None, None

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev_k, prev_v = self._get_prefix_kv(layer_idx)
        if prev_k is not None and prev_v is not None:
            k_out = torch.cat([prev_k, key_states], dim=-2)
            v_out = torch.cat([prev_v, value_states], dim=-2)
        else:
            k_out, v_out = key_states, value_states
        self._scratch[layer_idx] = (k_out, v_out)
        return k_out, v_out

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx in self._scratch:
            return int(self._scratch[layer_idx][0].shape[-2])
        if hasattr(self._base_cache, "get_seq_length"):
            return int(self._base_cache.get_seq_length(layer_idx))
        return 0

    def __len__(self) -> int:
        return len(self._base_cache) if hasattr(self._base_cache, "__len__") else len(self._scratch)


def _make_ephemeral_cache(past_key_values: Any) -> Any:
    if past_key_values is None:
        return None
    if isinstance(past_key_values, LastPassOnlyKVCache):
        return past_key_values.fork_ephemeral()
    return EphemeralHFCacheProxy(past_key_values)


def _locate_language_components(base_model: nn.Module) -> tuple[nn.Module, nn.Module, nn.Module]:
    if hasattr(base_model, "language_model"):
        lm = base_model.language_model
        decoder = lm.model if hasattr(lm, "model") else lm
        lm_head = getattr(lm, "lm_head", getattr(base_model, "lm_head", None))
        if lm_head is None:
            raise AttributeError("Could not locate `lm_head` on multimodal language_model.")
        return lm, decoder, lm_head

    if hasattr(base_model, "model") and hasattr(base_model, "lm_head"):
        inner = base_model.model
        decoder = inner.language_model if hasattr(inner, "language_model") else inner
        return base_model, decoder, base_model.lm_head

    raise AttributeError(
        f"Unsupported base_model architecture `{type(base_model).__name__}`."
    )


def _extract_layer_hidden(layer_output: Any) -> torch.Tensor:
    return layer_output[0] if isinstance(layer_output, tuple) else layer_output


def _build_base_model_from_loop_config(loop_config: Gemma4LoopConfig) -> nn.Module:
    base_cfg_dict = dict(loop_config.base_config)
    if base_cfg_dict.get("architectures") == ["SyntheticGemma4ForConditionalGeneration"] or base_cfg_dict.get("is_synthetic"):
        syn_cfg = SyntheticGemma4Config(
            vocab_size=int(base_cfg_dict.get("vocab_size", 512)),
            hidden_size=int(base_cfg_dict.get("hidden_size", 64)),
            intermediate_size=int(base_cfg_dict.get("intermediate_size", 128)),
            num_hidden_layers=int(base_cfg_dict.get("num_hidden_layers", 48)),
            num_attention_heads=int(base_cfg_dict.get("num_attention_heads", 4)),
            num_key_value_heads=int(base_cfg_dict.get("num_key_value_heads", 2)),
            rms_norm_eps=float(base_cfg_dict.get("rms_norm_eps", 1e-6)),
            num_kv_shared_layers=int(base_cfg_dict.get("num_kv_shared_layers", 12)),
            layer_types=list(base_cfg_dict.get("layer_types", [])),
        )
        return SyntheticGemma4ForConditionalGeneration(syn_cfg)

    if not _HAS_TRANSFORMERS:
        raise ImportError("transformers is required to instantiate a non-synthetic base model.")

    model_type = base_cfg_dict.get("model_type", "gemma3")
    hf_cfg = AutoConfig.for_model(model_type, **base_cfg_dict) if base_cfg_dict else AutoConfig.from_pretrained(loop_config.base_model_id)
    try:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_config(hf_cfg)
    except Exception:
        return AutoModelForCausalLM.from_config(hf_cfg)


class Gemma4LoopForConditionalGeneration(PreTrainedModel):
    """Hugging Face `auto_map` (`trust_remote_code=True`) Looped Transformer for VME-1.0.

    Compatible both with Hugging Face `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`
    and direct wrapping via `Gemma4LoopForConditionalGeneration(base_model=..., loop_config=...)`.
    """

    config_class = Gemma4LoopConfig
    base_model_prefix = "base_model"
    supports_gradient_checkpointing = True

    def __init__(
        self,
        config_or_base: Gemma4LoopConfig | nn.Module | None = None,
        loop_config: Any | None = None,
        *,
        base_model: nn.Module | None = None,
    ) -> None:
        if base_model is None and isinstance(config_or_base, nn.Module):
            base_model = config_or_base
            config_obj = None
        elif isinstance(config_or_base, Gemma4LoopConfig):
            config_obj = config_or_base
        else:
            config_obj = None

        if loop_config is not None:
            if isinstance(loop_config, Gemma4LoopConfig):
                resolved_loop_cfg = loop_config
            else:
                # Compatible with VME1LoopConfig dataclass from modeling_vme_loop.py
                raw_dict = (
                    loop_config.to_dict()
                    if hasattr(loop_config, "to_dict")
                    else asdict(loop_config)
                )
                resolved_loop_cfg = Gemma4LoopConfig(**raw_dict)
        elif config_obj is not None:
            resolved_loop_cfg = config_obj
        else:
            resolved_loop_cfg = Gemma4LoopConfig()

        resolved_loop_cfg.validate_base_model_id()

        if base_model is None:
            base_model = _build_base_model_from_loop_config(resolved_loop_cfg)

        if not resolved_loop_cfg.base_config and hasattr(base_model, "config"):
            raw_base_cfg = (
                base_model.config.to_dict()
                if hasattr(base_model.config, "to_dict")
                else asdict(base_model.config)
            )
            resolved_loop_cfg.base_config = raw_base_cfg

        super().__init__(resolved_loop_cfg)
        self.loop_config = resolved_loop_cfg
        self.base_model = base_model
        self._base_config = base_model.config
        self._lm, self._decoder, self._lm_head = _locate_language_components(base_model)

        self.layout: LayerLayoutReport = inspect_gemma4_layout(
            self._base_config,
            prelude_layers=self.loop_config.prelude_layers,
            core_layers=self.loop_config.core_layers,
            coda_layers=self.loop_config.coda_layers,
            enforce_shared_kv_boundary=self.loop_config.enforce_shared_kv_boundary,
            auto_avoid_shared_kv=self.loop_config.auto_avoid_shared_kv,
        )

        text_cfg = _get_text_config(self._base_config)
        hidden_size = int(_cfg_get(text_cfg, "hidden_size"))
        rms_eps = float(_cfg_get(text_cfg, "rms_norm_eps", self.loop_config.rms_norm_eps))

        ref_param = next(base_model.parameters())
        device, dtype = ref_param.device, ref_param.dtype

        self.loop_transition_norm = VMERMSNorm(hidden_size, eps=rms_eps).to(device=device, dtype=dtype)
        self.loop_alpha = nn.Parameter(
            torch.full((1,), float(self.loop_config.alpha_init), device=device, dtype=torch.float32)
        )
        self.adaptive_gate = AdaptiveDepthGate(
            hidden_size=hidden_size,
            hidden_ratio=self.loop_config.gate_hidden_ratio,
            dropout=self.loop_config.gate_dropout,
            eps=rms_eps,
        ).to(device=device, dtype=dtype)

        sample_layer = self._decoder.layers[0]
        self._layer_sig_params = set(inspect.signature(sample_layer.forward).parameters.keys())
        self._gradient_checkpointing = False

    @property
    def prelude_layers(self) -> nn.ModuleList:
        s, e = self.layout.prelude_range
        return nn.ModuleList(list(self._decoder.layers[s:e]))

    @property
    def core_layers(self) -> nn.ModuleList:
        s, e = self.layout.core_range
        return nn.ModuleList(list(self._decoder.layers[s:e]))

    @property
    def coda_layers(self) -> nn.ModuleList:
        s, e = self.layout.coda_range
        return nn.ModuleList(list(self._decoder.layers[s:e]))

    def get_input_embeddings(self) -> nn.Module:
        return self._decoder.embed_tokens

    def _prepare_multimodal_embeddings(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either `input_ids` or `inputs_embeds` must be provided.")
            inputs_embeds = self._decoder.embed_tokens(input_ids)
            text_cfg = _get_text_config(self._base_config)
            if _cfg_get(text_cfg, "normalize_embeddings", False) or getattr(
                self._decoder, "normalize_embeddings", False
            ):
                hidden_size = int(_cfg_get(text_cfg, "hidden_size"))
                inputs_embeds = inputs_embeds * math.sqrt(hidden_size)

        if pixel_values is not None and hasattr(self.base_model, "get_image_features"):
            image_features = self.base_model.get_image_features(pixel_values)
            image_token_id = _cfg_get(self._base_config, "image_token_index", None) or _cfg_get(
                self._base_config, "image_token_id", None
            )
            if input_ids is not None and image_token_id is not None:
                special_image_mask = (input_ids == image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)
        return inputs_embeds

    def _compute_position_embeddings(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
    ) -> dict[str, Any]:
        pos_map: dict[str, Any] = {}
        if hasattr(self._decoder, "rotary_emb"):
            pos_map["full_attention"] = self._decoder.rotary_emb(hidden_states, position_ids)
        if hasattr(self._decoder, "rotary_emb_local"):
            pos_map["sliding_attention"] = self._decoder.rotary_emb_local(hidden_states, position_ids)
        return pos_map

    def _build_layer_kwargs(
        self,
        layer_idx: int,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor,
        past_key_value: Any,
        use_cache: bool,
        cache_position: torch.LongTensor,
        position_embeddings_map: dict[str, Any],
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if "attention_mask" in self._layer_sig_params:
            kwargs["attention_mask"] = attention_mask
        if "position_ids" in self._layer_sig_params:
            kwargs["position_ids"] = position_ids
        if "past_key_value" in self._layer_sig_params:
            kwargs["past_key_value"] = past_key_value
        elif "past_key_values" in self._layer_sig_params:
            kwargs["past_key_values"] = past_key_value
        if "use_cache" in self._layer_sig_params:
            kwargs["use_cache"] = use_cache
        if "cache_position" in self._layer_sig_params:
            kwargs["cache_position"] = cache_position
        if "position_embeddings" in self._layer_sig_params and position_embeddings_map:
            lt = self.layout.layer_types[layer_idx]
            kwargs["position_embeddings"] = position_embeddings_map.get(lt) or next(
                iter(position_embeddings_map.values())
            )
        return kwargs

    def _run_layer_range(
        self,
        start_idx: int,
        end_idx: int,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor,
        past_key_value: Any,
        use_cache: bool,
        cache_position: torch.LongTensor,
        position_embeddings_map: dict[str, Any],
    ) -> torch.Tensor:
        for idx in range(start_idx, end_idx):
            layer = self._decoder.layers[idx]
            layer_kwargs = self._build_layer_kwargs(
                layer_idx=idx,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings_map=position_embeddings_map,
            )
            if self._gradient_checkpointing and self.training and not use_cache:
                def _custom_forward(
                    hs: torch.Tensor,
                    _layer: nn.Module = layer,
                    _kw: dict[str, Any] = layer_kwargs,
                ) -> torch.Tensor:
                    return _extract_layer_hidden(_layer(hs, **_kw))

                hidden_states = torch.utils.checkpoint.checkpoint(
                    _custom_forward, hidden_states, use_reentrant=False
                )
            else:
                hidden_states = _extract_layer_hidden(layer(hidden_states, **layer_kwargs))
        return hidden_states

    @staticmethod
    def _commit_ephemeral_core_cache(
        c_start: int,
        c_end: int,
        ephemeral_cache: Any,
        persistent_cache: Any,
    ) -> None:
        if isinstance(ephemeral_cache, LastPassOnlyKVCache) and isinstance(
            persistent_cache, LastPassOnlyKVCache
        ):
            for idx in range(c_start, c_end):
                while len(persistent_cache.key_cache) <= idx:
                    persistent_cache.key_cache.append(torch.empty(0))
                    persistent_cache.value_cache.append(torch.empty(0))
                if idx < len(ephemeral_cache.key_cache):
                    persistent_cache.key_cache[idx] = ephemeral_cache.key_cache[idx]
                    persistent_cache.value_cache[idx] = ephemeral_cache.value_cache[idx]
        elif isinstance(ephemeral_cache, EphemeralHFCacheProxy):
            for idx in range(c_start, c_end):
                if idx in ephemeral_cache._scratch:
                    k_full, v_full = ephemeral_cache._scratch[idx]
                    prev_len = (
                        persistent_cache.get_seq_length(idx)
                        if hasattr(persistent_cache, "get_seq_length")
                        else 0
                    )
                    persistent_cache.update(k_full[..., prev_len:, :], v_full[..., prev_len:, :], idx)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        num_loops: int | None = None,
        use_adaptive_gate: bool | None = None,
        return_loop_diagnostics: bool = False,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast | Gemma4LoopOutput:
        active_use_cache = bool(use_cache) if use_cache is not None else False
        if active_use_cache and past_key_values is None:
            past_key_values = LastPassOnlyKVCache()

        hidden_states = self._prepare_multimodal_embeddings(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
        )
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device

        past_seen = 0
        if past_key_values is not None and hasattr(past_key_values, "get_seq_length"):
            past_seen = int(past_key_values.get_seq_length(0))

        cache_position = torch.arange(past_seen, past_seen + seq_len, device=device, dtype=torch.long)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)

        pos_emb_map = self._compute_position_embeddings(hidden_states, position_ids)

        # Prelude
        p_start, p_end = self.layout.prelude_range
        hidden_states = self._run_layer_range(
            p_start,
            p_end,
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_values if active_use_cache else None,
            use_cache=active_use_cache,
            cache_position=cache_position,
            position_embeddings_map=pos_emb_map,
        )

        # Core Pass 1
        c_start, c_end = self.layout.core_range
        adaptive_on = (
            self.loop_config.adaptive_gate_enabled
            if use_adaptive_gate is None
            else bool(use_adaptive_gate)
        )
        requested_loops = (
            self.loop_config.default_num_loops if num_loops is None else int(num_loops)
        )
        requested_loops = max(1, min(requested_loops, self.loop_config.max_loops))

        might_run_pass2 = (requested_loops >= 2) or adaptive_on
        pass1_cache = (
            _make_ephemeral_cache(past_key_values)
            if (active_use_cache and might_run_pass2)
            else (past_key_values if active_use_cache else None)
        )
        h_pass1 = self._run_layer_range(
            c_start,
            c_end,
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=pass1_cache,
            use_cache=active_use_cache,
            cache_position=cache_position,
            position_embeddings_map=pos_emb_map,
        )

        gate_logits: torch.Tensor | None = None
        gate_probs: torch.Tensor | None = None
        routed_to_pass2: torch.Tensor | None = None
        h_pass2: torch.Tensor | None = None
        effective_loops = 1

        if adaptive_on and num_loops is None:
            gate_logits, gate_probs = self.adaptive_gate(
                h_pass1,
                attention_mask=attention_mask,
                pooling=self.loop_config.gate_pooling,
            )
            routed_to_pass2 = gate_probs >= self.loop_config.gate_threshold
            run_pass2 = bool(routed_to_pass2.any().item())
        else:
            run_pass2 = requested_loops >= 2
            routed_to_pass2 = torch.full((batch_size,), run_pass2, device=device, dtype=torch.bool)

        if run_pass2:
            normed_h1 = self.loop_transition_norm(h_pass1)
            core_pass2_out = self._run_layer_range(
                c_start,
                c_end,
                normed_h1,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values if active_use_cache else None,
                use_cache=active_use_cache,
                cache_position=cache_position,
                position_embeddings_map=pos_emb_map,
            )
            gate_scale = torch.tanh(self.loop_alpha).to(dtype=h_pass1.dtype)
            candidate_h2 = h_pass1 + gate_scale * (core_pass2_out - h_pass1)
            if adaptive_on and num_loops is None and not bool(routed_to_pass2.all().item()):
                mask_3d = routed_to_pass2.view(batch_size, 1, 1).to(dtype=h_pass1.dtype)
                h_core_out = mask_3d * candidate_h2 + (1.0 - mask_3d) * h_pass1
            else:
                h_core_out = candidate_h2
            h_pass2 = h_core_out
            effective_loops = 2
        else:
            if active_use_cache and might_run_pass2 and past_key_values is not None:
                self._commit_ephemeral_core_cache(c_start, c_end, pass1_cache, past_key_values)
            h_core_out = h_pass1

        # Coda
        d_start, d_end = self.layout.coda_range
        h_final = self._run_layer_range(
            d_start,
            d_end,
            h_core_out,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_values if active_use_cache else None,
            use_cache=active_use_cache,
            cache_position=cache_position,
            position_embeddings_map=pos_emb_map,
        )

        if hasattr(self._decoder, "norm") and self._decoder.norm is not None:
            h_final = self._decoder.norm(h_final)

        logits = self._lm_head(h_final)
        softcap = _cfg_get(_get_text_config(self._base_config), "final_logit_softcapping", None)
        if softcap is not None:
            cap = float(softcap)
            logits = torch.tanh(logits / cap) * cap

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if return_loop_diagnostics:
            return Gemma4LoopOutput(
                loss=loss,
                logits=logits,
                past_key_values=past_key_values if active_use_cache else None,
                pass1_hidden_state=h_pass1,
                pass2_hidden_state=h_pass2,
                gate_logits=gate_logits,
                gate_probs=gate_probs,
                routed_to_pass2=routed_to_pass2,
                effective_loops=effective_loops,
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values if active_use_cache else None,
        )

    @torch.no_grad()
    def generate_text(
        self,
        input_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 128,
        eos_token_id: int | None = None,
        num_loops: int | None = None,
        use_adaptive_gate: bool | None = None,
    ) -> dict[str, Any]:
        """Greedy autoregressive generation using Last-Pass-Only KV Cache."""
        self.eval()
        cur_ids = input_ids
        past_kv = LastPassOnlyKVCache()
        generated: list[int] = []
        last_gate_prob: float | None = None
        routed_pass2 = False

        for step in range(max_new_tokens):
            step_in = cur_ids if step == 0 else cur_ids[:, -1:]
            out = self.forward(
                input_ids=step_in,
                past_key_values=past_kv,
                use_cache=True,
                num_loops=num_loops,
                use_adaptive_gate=use_adaptive_gate,
                return_loop_diagnostics=(step == 0),
            )
            past_kv = out.past_key_values
            if step == 0 and isinstance(out, Gemma4LoopOutput):
                if out.gate_probs is not None:
                    last_gate_prob = float(out.gate_probs[0].item())
                if out.routed_to_pass2 is not None:
                    routed_pass2 = bool(out.routed_to_pass2[0].item())
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tok_val = int(next_tok.item())
            generated.append(tok_val)
            cur_ids = torch.cat([cur_ids, next_tok], dim=-1)
            if eos_token_id is not None and tok_val == eos_token_id:
                break

        return {
            "output_ids": cur_ids,
            "generated_ids": generated,
            "gate_prob": last_gate_prob,
            "routed_to_pass2": routed_pass2,
            "kv_cache_seq_len": past_kv.get_seq_length(self.layout.core_range[0]),
        }

    def configure_trainable_parameters(
        self,
        mode: Literal[
            "stage1_gate_warmup",
            "stage1_core_full_ft",
            "stage3_rft_core",
            "stage4_gate_only",
            "all",
        ],
    ) -> dict[str, int]:
        for p in self.parameters():
            p.requires_grad = False

        if mode == "stage1_gate_warmup":
            self.loop_alpha.requires_grad = True
            for p in self.loop_transition_norm.parameters():
                p.requires_grad = True
        elif mode in ("stage1_core_full_ft", "stage3_rft_core"):
            self.loop_alpha.requires_grad = True
            for p in self.loop_transition_norm.parameters():
                p.requires_grad = True
            c_start, c_end = self.layout.core_range
            for idx in range(c_start, c_end):
                for p in self._decoder.layers[idx].parameters():
                    p.requires_grad = True
        elif mode == "stage4_gate_only":
            for p in self.adaptive_gate.parameters():
                p.requires_grad = True
        elif mode == "all":
            for p in self.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unknown trainable parameter mode: {mode}")
        return self.parameter_summary()

    def parameter_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        c_start, c_end = self.layout.core_range
        core_total = sum(
            p.numel() for idx in range(c_start, c_end) for p in self._decoder.layers[idx].parameters()
        )
        core_trainable = sum(
            p.numel()
            for idx in range(c_start, c_end)
            for p in self._decoder.layers[idx].parameters()
            if p.requires_grad
        )
        gate_total = sum(p.numel() for p in self.adaptive_gate.parameters())
        gate_trainable = sum(p.numel() for p in self.adaptive_gate.parameters() if p.requires_grad)
        loop_bridge_trainable = int(self.loop_alpha.requires_grad) * self.loop_alpha.numel() + sum(
            p.numel() for p in self.loop_transition_norm.parameters() if p.requires_grad
        )
        return {
            "total_params": total,
            "trainable_params": trainable,
            "core_total_params": core_total,
            "core_trainable_params": core_trainable,
            "loop_bridge_trainable_params": loop_bridge_trainable,
            "adaptive_gate_total_params": gate_total,
            "adaptive_gate_trainable_params": gate_trainable,
        }

    def save_hf_auto_map_bundle(self, save_dir: str | Path) -> Path:
        """Export self-contained HF `trust_remote_code=True` (`auto_map`) directory."""
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).resolve(), out / "modeling_gemma4_loop.py")
        self.loop_config.save_json(out / "config.json")
        self.loop_config.save_json(out / "vme_loop_config.json")
        (out / "layout_report.json").write_text(
            json.dumps(self.layout.to_dict(), indent=2), encoding="utf-8"
        )
        torch.save(self.state_dict(), out / "pytorch_model.bin")
        loop_flat: dict[str, torch.Tensor] = {
            "loop_alpha": self.loop_alpha.detach().cpu().contiguous(),
        }
        for k, v in self.loop_transition_norm.state_dict().items():
            loop_flat[f"loop_transition_norm.{k}"] = v.detach().cpu().contiguous()
        for k, v in self.adaptive_gate.state_dict().items():
            loop_flat[f"adaptive_gate.{k}"] = v.detach().cpu().contiguous()

        try:
            from safetensors.torch import save_file as safetensors_save_file

            safetensors_save_file(loop_flat, str(out / "vme_loop_modules.safetensors"))
        except ImportError:
            torch.save(
                {
                    "loop_alpha": self.loop_alpha.detach().cpu(),
                    "loop_transition_norm": self.loop_transition_norm.state_dict(),
                    "adaptive_gate": self.adaptive_gate.state_dict(),
                },
                out / "vme_loop_modules.pt",
            )
        return out

    def load_vme_modules(self, checkpoint_dir: str | Path) -> None:
        ckpt_dir = Path(checkpoint_dir)
        st_path = ckpt_dir / "vme_loop_modules.safetensors"
        if st_path.exists():
            from safetensors.torch import load_file as safetensors_load_file

            flat = safetensors_load_file(str(st_path), device="cpu")
            with torch.no_grad():
                self.loop_alpha.copy_(flat["loop_alpha"].to(self.loop_alpha.device, self.loop_alpha.dtype))
            norm_sd = {
                k.removeprefix("loop_transition_norm."): v
                for k, v in flat.items()
                if k.startswith("loop_transition_norm.")
            }
            gate_sd = {
                k.removeprefix("adaptive_gate."): v
                for k, v in flat.items()
                if k.startswith("adaptive_gate.")
            }
            self.loop_transition_norm.load_state_dict(norm_sd)
            self.adaptive_gate.load_state_dict(gate_sd)
            return

        ckpt = ckpt_dir / "vme_loop_modules.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        with torch.no_grad():
            self.loop_alpha.copy_(state["loop_alpha"].to(self.loop_alpha.device, self.loop_alpha.dtype))
        self.loop_transition_norm.load_state_dict(state["loop_transition_norm"])
        self.adaptive_gate.load_state_dict(state["adaptive_gate"])


# ==============================================================================
# Standalone Synthetic Gemma-4 Backbone & Step-0 Smoke Test
# ==============================================================================


@dataclass
class SyntheticGemma4Config:
    vocab_size: int = 512
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 48
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-6
    num_kv_shared_layers: int = 12
    layer_types: list[str] = field(default_factory=list)
    architectures: list[str] = field(default_factory=lambda: ["SyntheticGemma4ForConditionalGeneration"])
    is_synthetic: bool = True

    def __post_init__(self) -> None:
        if not self.layer_types:
            shared_start = self.num_hidden_layers - self.num_kv_shared_layers
            self.layer_types = [
                ("full_attention" if (i + 1) % 6 == 0 else "sliding_attention")
                + ("_kv_shared" if i >= shared_start else "")
                for i in range(self.num_hidden_layers)
            ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _SyntheticDecoderLayer(nn.Module):
    def __init__(self, config: SyntheticGemma4Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads

        self.input_layernorm = VMERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        self.post_attention_layernorm = VMERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: Any = None,
        use_cache: bool = False,
        cache_position: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor]:
        bsz, q_len, _ = hidden_states.shape
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)

        q = self.q_proj(normed).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(normed).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(normed).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        if use_cache and past_key_value is not None:
            k, v = past_key_value.update(k, v, self.layer_idx)

        kv_len = k.shape[-2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if q_len > 1:
            past_len = kv_len - q_len
            causal = torch.triu(
                torch.full((q_len, kv_len), float("-inf"), device=scores.device, dtype=scores.dtype),
                diagonal=past_len + 1,
            )
            scores = scores + causal.unsqueeze(0).unsqueeze(0)

        attn_probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        hidden_states = residual + self.o_proj(attn_out)

        residual = hidden_states
        mlp_in = self.post_attention_layernorm(hidden_states)
        mlp_out = self.down_proj(F.silu(self.gate_proj(mlp_in)) * self.up_proj(mlp_in))
        return (residual + mlp_out,)


class _SyntheticDecoderModel(nn.Module):
    def __init__(self, config: SyntheticGemma4Config) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [_SyntheticDecoderLayer(config, idx) for idx in range(config.num_hidden_layers)]
        )
        self.norm = VMERMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        hs = self.embed_tokens(input_ids)
        for layer in self.layers:
            hs = layer(
                hs,
                attention_mask=attention_mask,
                past_key_value=past_key_values if use_cache else None,
                use_cache=use_cache,
            )[0]
        return self.norm(hs)


class SyntheticGemma4ForConditionalGeneration(nn.Module):
    def __init__(self, config: SyntheticGemma4Config | None = None) -> None:
        super().__init__()
        self.config = config or SyntheticGemma4Config()
        self.model = _SyntheticDecoderModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool = False,
    ) -> CausalLMOutputWithPast:
        if use_cache and past_key_values is None:
            past_key_values = LastPassOnlyKVCache()
        h = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values if use_cache else None,
        )


def smoke_test_step0(seed: int = 42, tolerance: float = 1e-5) -> dict[str, Any]:
    """Run deterministic Step-0 mathematical identity, KV-cache invariance, and gradient proof."""
    torch.manual_seed(seed)
    syn_cfg = SyntheticGemma4Config(
        vocab_size=256,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_kv_shared_layers=12,
    )
    base_model = SyntheticGemma4ForConditionalGeneration(syn_cfg)
    base_model.eval()
    input_ids = torch.randint(1, syn_cfg.vocab_size, (2, 14), dtype=torch.long)
    labels = input_ids.clone()

    with torch.no_grad():
        base_out = base_model(input_ids=input_ids, labels=labels, use_cache=False)

    loop_cfg = Gemma4LoopConfig(
        base_model_id="google/gemma-4-12B",
        prelude_layers=12,
        core_layers=24,
        coda_layers=12,
        alpha_init=0.0,
    )
    model = Gemma4LoopForConditionalGeneration(base_model=base_model, loop_config=loop_cfg)
    model.eval()

    with torch.no_grad():
        vme_out = model(
            input_ids=input_ids,
            labels=labels,
            use_cache=False,
            num_loops=2,
            return_loop_diagnostics=True,
        )

    abs_loss_diff = abs(float(vme_out.loss.item()) - float(base_out.loss.item()))
    max_logit_diff = float((vme_out.logits - base_out.logits).abs().max().item())
    max_hidden_diff = float((vme_out.pass2_hidden_state - vme_out.pass1_hidden_state).abs().max().item())

    # KV cache invariance across Pass 1 and Pass 2 autoregressive decoding
    seq_len = int(input_ids.shape[1])
    prefix_ids = input_ids[:, :-2]
    step1_tok = input_ids[:, -2:-1]
    step2_tok = input_ids[:, -1:]
    with torch.no_grad():
        cache_p1 = LastPassOnlyKVCache()
        model(input_ids=prefix_ids, past_key_values=cache_p1, use_cache=True, num_loops=1)
        model(input_ids=step1_tok, past_key_values=cache_p1, use_cache=True, num_loops=1)
        model(input_ids=step2_tok, past_key_values=cache_p1, use_cache=True, num_loops=1)

        cache_p2 = LastPassOnlyKVCache()
        model(input_ids=prefix_ids, past_key_values=cache_p2, use_cache=True, num_loops=2)
        model(input_ids=step1_tok, past_key_values=cache_p2, use_cache=True, num_loops=2)
        model(input_ids=step2_tok, past_key_values=cache_p2, use_cache=True, num_loops=2)

    core_first = model.layout.core_range[0]
    kv_len_p1 = cache_p1.get_seq_length(core_first)
    kv_len_p2 = cache_p2.get_seq_length(core_first)
    kv_cache_invariance = (kv_len_p1 == seq_len) and (kv_len_p2 == seq_len)

    # Non-zero Step-0 gradient on alpha
    model.configure_trainable_parameters("stage1_gate_warmup")
    model.zero_grad(set_to_none=True)
    model.train()
    grad_out = model(input_ids=input_ids, labels=labels, use_cache=False, num_loops=2)
    grad_out.loss.backward()
    alpha_grad = float(model.loop_alpha.grad.detach().abs().max().item())

    # Adaptive gate smoke verification
    model.eval()
    with torch.no_grad():
        model.adaptive_gate.fc2.weight.zero_()
        model.adaptive_gate.fc2.bias.fill_(-4.0)
        ag_sys1 = model(input_ids=input_ids, use_adaptive_gate=True, return_loop_diagnostics=True)
        model.adaptive_gate.fc2.bias.fill_(4.0)
        ag_sys2 = model(input_ids=input_ids, use_adaptive_gate=True, return_loop_diagnostics=True)
    adaptive_ok = (ag_sys1.effective_loops == 1) and (ag_sys2.effective_loops == 2)

    passed = (
        model.layout.core_respects_shared_kv_boundary
        and abs_loss_diff <= tolerance
        and max_logit_diff <= tolerance
        and max_hidden_diff <= tolerance
        and kv_cache_invariance
        and alpha_grad > 0.0
        and adaptive_ok
    )

    return {
        "wrapper_class": "Gemma4LoopForConditionalGeneration",
        "auto_map": loop_cfg.auto_map,
        "layout": model.layout.to_dict(),
        "abs_loss_diff": abs_loss_diff,
        "max_logit_abs_diff": max_logit_diff,
        "max_pass2_vs_pass1_hidden_diff": max_hidden_diff,
        "kv_cache_invariance": {
            "passed": kv_cache_invariance,
            "kv_cache_len_pass1": kv_len_p1,
            "kv_cache_len_pass2": kv_len_p2,
            "expected_seq_len": seq_len,
        },
        "alpha_grad": alpha_grad,
        "adaptive_gate_routing_verified": adaptive_ok,
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="VME-1.0 Gemma4LoopForConditionalGeneration (`auto_map`) CLI."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run Step-0 identity, KV-cache invariance, and alpha_grad > 0 proof.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.smoke_test:
        report = smoke_test_step0(seed=args.seed)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["passed"] else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
