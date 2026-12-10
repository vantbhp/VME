"""VME-1.0 Looped Multimodal Transformer (System 1 / System 2 Adaptive Depth: 12-24-12).

Retrofits encoder-free multimodal `google/gemma-4-12B` (Base) into a Looped Transformer:
  Prelude (12 layers, 1 pass) -> Core (24 layers, up to 2 passes) -> Coda (12 layers, 1 pass)

Key guarantees:
  1. Dynamic Layer Inspection reads `config.json` (`layer_types` & Shared KV Cache tail)
     and ensures Core never cuts across the Shared KV Cache boundary.
  2. Zero-Init Residual Gate (`alpha = 0.0`) guarantees exact Step-0 mathematical identity:
       h_pass2 = h_pass1 + torch.tanh(alpha) * (Core(RMSNorm(h_pass1)) - h_pass1)
     so `eval_loss(VME-1.0-Init) == eval_loss(google/gemma-4-12B)` to >= 4 decimal places
     while preserving non-zero Step-0 gradient `d(tanh(alpha))/d(alpha)|_{alpha=0} = 1`.
  3. Last-Pass-Only KV-Cache Commit (Dory1.0-style): intermediate Core passes use an
     ephemeral read-only prefix view so KV-cache sequence length never bloats across loops.
  4. Adaptive Depth Gate (Stage 4): lightweight router after Pass 1 directing only the
     hardest ~25-30% queries into Pass 2.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

# Disable HF Hub remote kernel monkey-patching (e.g. kernels-community/activation:GeluTanh)
# which spams fallback warnings on every layer forward in offline/Blackwell environments.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers.modeling_outputs import CausalLMOutputWithPast
except ImportError:  # pragma: no cover - lightweight offline fallback

    @dataclass
    class CausalLMOutputWithPast:  # type: ignore[no-redef]
        loss: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        past_key_values: Any = None
        hidden_states: tuple[torch.Tensor, ...] | None = None
        attentions: tuple[torch.Tensor, ...] | None = None


@dataclass
class VME1LoopOutput:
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
    """Result of dynamic Gemma-4 config inspection for 12-24-12 partitioning."""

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VME1LoopConfig:
    """Configuration for VME-1.0 Looped Multimodal Transformer."""

    base_model_id: str = "google/gemma-4-12B"
    forbid_instruct_base: bool = True
    prelude_layers: int = 12
    core_layers: int = 24
    coda_layers: int = 12
    max_loops: int = 2
    default_num_loops: int = 2
    alpha_init: float = 0.0
    rms_norm_eps: float = 1e-6
    enforce_shared_kv_boundary: bool = True
    adaptive_gate_enabled: bool = False
    gate_threshold: float = 0.5
    gate_hidden_ratio: float = 0.25
    gate_dropout: float = 0.1
    gate_pooling: Literal["last_token", "mean"] = "last_token"
    extra: dict[str, Any] = field(default_factory=dict)

    def validate_base_model_id(self) -> None:
        if not self.forbid_instruct_base:
            return
        lowered = self.base_model_id.lower().rstrip("/")
        forbidden_suffixes = ("-it", "_it", "-instruct", "_instruct")
        if any(lowered.endswith(suf) for suf in forbidden_suffixes):
            raise ValueError(
                f"Forbidden base checkpoint '{self.base_model_id}': VME-1.0 MUST start from "
                "Base `google/gemma-4-12B` (never `-it` / `-instruct`) to avoid long-prompt "
                "`thought\\n` attractor loops."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path

    @classmethod
    def from_json(cls, path: str | Path) -> "VME1LoopConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)


def _get_text_config(config: Any) -> Any:
    """Extract text sub-config from multimodal Gemma-4 config or return flat config."""
    if isinstance(config, dict):
        return config.get("text_config", config)
    return getattr(config, "text_config", config)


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
) -> LayerLayoutReport:
    """Dynamically inspect Gemma-4 `config.json` for `layer_types` & Shared KV Cache boundaries.

    Guarantees:
      - `prelude_layers + core_layers + coda_layers == num_hidden_layers`
      - Core block `[prelude_layers, prelude_layers + core_layers)` NEVER crosses into
        the upper Shared KV Cache layers.
    """
    text_cfg = _get_text_config(config)
    num_layers = int(_cfg_get(text_cfg, "num_hidden_layers", 0))
    if num_layers <= 0:
        raise ValueError("Unable to determine `num_hidden_layers` from model config.")

    total_requested = prelude_layers + core_layers + coda_layers
    if total_requested != num_layers:
        raise ValueError(
            f"Layer partition ({prelude_layers}-{core_layers}-{coda_layers} = {total_requested}) "
            f"does not match model `num_hidden_layers` ({num_layers})."
        )

    raw_layer_types = _cfg_get(text_cfg, "layer_types", None)
    if raw_layer_types is None:
        # Fallback for Gemma configs encoding sliding pattern via sliding_window_pattern
        pattern = int(_cfg_get(text_cfg, "sliding_window_pattern", 6))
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

    # Detect Shared KV Cache tail boundary from Gemma-3n/Gemma-4 style metadata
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

    prelude_range = (0, prelude_layers)
    core_range = (prelude_layers, prelude_layers + core_layers)
    coda_range = (prelude_layers + core_layers, num_layers)

    core_respects_boundary = core_range[1] <= shared_kv_start_idx
    if enforce_shared_kv_boundary and not core_respects_boundary:
        raise ValueError(
            f"Core block {core_range} cuts across the Shared KV Cache region starting at "
            f"layer {shared_kv_start_idx} (num_kv_shared_layers={num_kv_shared_resolved}). "
            f"Adjust partition so prelude + core <= {shared_kv_start_idx}."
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
    )


def inspect_gemma4_config_json(
    config_json_path: str | Path,
    prelude_layers: int = 12,
    core_layers: int = 24,
    coda_layers: int = 12,
    enforce_shared_kv_boundary: bool = True,
) -> LayerLayoutReport:
    """Load a local `config.json` file directly and run `inspect_gemma4_layout`."""
    raw = json.loads(Path(config_json_path).read_text(encoding="utf-8"))
    return inspect_gemma4_layout(
        raw,
        prelude_layers=prelude_layers,
        core_layers=core_layers,
        coda_layers=coda_layers,
        enforce_shared_kv_boundary=enforce_shared_kv_boundary,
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
    """Lightweight System 1 / System 2 router operating on Pass 1 hidden states.

    Trained in Stage 4 with the entire VME-1.0-RFT backbone frozen, routing only
    the hardest ~25-30% prompts into Pass 2.
    """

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
        if attention_mask is None:
            if pooling == "mean":
                return hidden_states.mean(dim=1)
            return hidden_states[:, -1, :]

        if attention_mask.ndim == 4:
            # Causal 4D mask -> fallback to last position
            if pooling == "mean":
                return hidden_states.mean(dim=1)
            return hidden_states[:, -1, :]

        mask = attention_mask.to(dtype=hidden_states.dtype)
        if pooling == "mean":
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            return (hidden_states * mask.unsqueeze(-1)).sum(dim=1) / denom

        # Select last non-padding token index per batch element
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
    """Dory1.0-style KV cache ensuring intermediate loop passes never bloat memory.

    Supports both Hugging Face `DynamicCache`-like `.update(k, v, layer_idx)` API
    and direct indexing. For intermediate Core passes, `.fork_ephemeral()` creates
    a read-only prefix view whose appended keys/values live only for that pass and
    are discarded immediately afterwards.
    """

    def __init__(self, key_cache: list[torch.Tensor] | None = None, value_cache: list[torch.Tensor] | None = None) -> None:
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
        """Shallow-copy tensor references so intermediate passes never mutate persistent lists."""
        return LastPassOnlyKVCache(key_cache=list(self.key_cache), value_cache=list(self.value_cache))


class EphemeralHFCacheProxy:
    """Non-mutating proxy around a Hugging Face `Cache` (e.g. `DynamicCache`) for intermediate Core passes.

    Reads prefix K/V from the underlying persistent cache without mutating it, so only
    the final Core pass commits K/V entries into `past_key_values`.
    """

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
    # For Hugging Face transformers v5 Cache/DynamicCache: shallow-copy layer containers
    # so Pass 1 reads prefix tensors without mutating persistent `past_key_values`.
    if hasattr(past_key_values, "layers") and isinstance(getattr(past_key_values, "layers"), list):
        cloned = copy.copy(past_key_values)
        cloned.layers = [copy.copy(layer_cache) for layer_cache in past_key_values.layers]
        return cloned
    return EphemeralHFCacheProxy(past_key_values)


def _locate_language_components(base_model: nn.Module) -> tuple[nn.Module, nn.Module, nn.Module]:
    """Locate `(language_backbone, decoder_model, lm_head)` across Gemma-4 multimodal & text models."""
    # Pattern A: Multimodal wrapper (e.g., Gemma3/4ForConditionalGeneration) -> base_model.language_model
    if hasattr(base_model, "language_model"):
        lm = base_model.language_model
        decoder = lm.model if hasattr(lm, "model") else lm
        lm_head = getattr(lm, "lm_head", getattr(base_model, "lm_head", None))
        if lm_head is None:
            raise AttributeError("Could not locate `lm_head` on multimodal language_model.")
        return lm, decoder, lm_head

    # Pattern B: CausalLM (base_model.model + base_model.lm_head)
    if hasattr(base_model, "model") and hasattr(base_model, "lm_head"):
        inner = base_model.model
        decoder = inner.language_model if hasattr(inner, "language_model") else inner
        return base_model, decoder, base_model.lm_head

    raise AttributeError(
        f"Unsupported base_model architecture `{type(base_model).__name__}`: expected "
        "`.language_model` or `.model` + `.lm_head`."
    )


def _extract_layer_hidden(layer_output: Any) -> torch.Tensor:
    if isinstance(layer_output, tuple):
        return layer_output[0]
    return layer_output


class VME1LoopForConditionalGeneration(nn.Module):
    """Looped Multimodal Transformer wrapper for `google/gemma-4-12B` (12-24-12).

    Preserves multimodal inputs (`pixel_values`, `inputs_embeds`, `token_type_ids`) while
    executing the decoder in 3 dynamically verified blocks:
      - Prelude: layers `[0, prelude_layers)` — runs 1 pass
      - Core: layers `[prelude_layers, prelude_layers + core_layers)` — runs 1 or 2 passes
        with Zero-Init Residual Gate `h_pass2 = h_pass1 + tanh(alpha) * (Core(RMSNorm(h_pass1)) - h_pass1)`
      - Coda: layers `[prelude_layers + core_layers, num_hidden_layers)` — runs 1 pass
    """

    def __init__(
        self,
        base_model: nn.Module,
        loop_config: VME1LoopConfig | None = None,
    ) -> None:
        super().__init__()
        self.loop_config = loop_config or VME1LoopConfig()
        self.loop_config.validate_base_model_id()

        self.base_model = base_model
        self.config = base_model.config
        self._lm, self._decoder, self._lm_head = _locate_language_components(base_model)

        self.layout: LayerLayoutReport = inspect_gemma4_layout(
            self.config,
            prelude_layers=self.loop_config.prelude_layers,
            core_layers=self.loop_config.core_layers,
            coda_layers=self.loop_config.coda_layers,
            enforce_shared_kv_boundary=self.loop_config.enforce_shared_kv_boundary,
        )

        text_cfg = _get_text_config(self.config)
        hidden_size = int(_cfg_get(text_cfg, "hidden_size"))
        rms_eps = float(_cfg_get(text_cfg, "rms_norm_eps", self.loop_config.rms_norm_eps))

        ref_param = next(base_model.parameters())
        device, dtype = ref_param.device, ref_param.dtype

        # Zero-Init Residual Gate components
        self.loop_transition_norm = VMERMSNorm(hidden_size, eps=rms_eps).to(device=device, dtype=dtype)
        self.loop_alpha = nn.Parameter(
            torch.full((1,), float(self.loop_config.alpha_init), device=device, dtype=torch.float32)
        )

        # Stage 4 Adaptive Depth Gate router
        self.adaptive_gate = AdaptiveDepthGate(
            hidden_size=hidden_size,
            hidden_ratio=self.loop_config.gate_hidden_ratio,
            dropout=self.loop_config.gate_dropout,
            eps=rms_eps,
        ).to(device=device, dtype=dtype)

        # Cache supported kwargs of decoder layer forward once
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

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict[str, Any] | None = None) -> None:
        self._gradient_checkpointing = True
        if hasattr(self.base_model, "gradient_checkpointing_enable"):
            try:
                self.base_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
                )
            except TypeError:
                self.base_model.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self) -> None:
        self._gradient_checkpointing = False
        if hasattr(self.base_model, "gradient_checkpointing_disable"):
            self.base_model.gradient_checkpointing_disable()

    def get_input_embeddings(self) -> nn.Module:
        return self._decoder.embed_tokens

    def _prepare_multimodal_embeddings(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        # Native Gemma-4 Unified multimodal vision path (`base_model.model.get_placeholder_mask` & `get_image_features`)
        outer_mm = getattr(self.base_model, "model", None)
        if (
            pixel_values is not None
            and outer_mm is not None
            and hasattr(outer_mm, "get_placeholder_mask")
            and hasattr(outer_mm, "get_image_features")
        ):
            image_mask, video_mask, audio_mask = outer_mm.get_placeholder_mask(input_ids, inputs_embeds)
            multimodal_mask = image_mask | video_mask | audio_mask
            if inputs_embeds is None:
                if input_ids is None:
                    raise ValueError("Either `input_ids` or `inputs_embeds` must be provided.")
                pad_id = int(getattr(outer_mm.config.text_config, "pad_token_id", 0) or 0)
                llm_input_ids = torch.where(multimodal_mask, pad_id, input_ids)
                inputs_embeds = outer_mm.get_input_embeddings()(llm_input_ids)
            image_position_ids = kwargs.get("image_position_ids")
            enc_out = outer_mm.get_image_features(pixel_values, image_position_ids, return_dict=True)
            pool_out = enc_out.pooler_output
            image_features = (
                torch.cat(pool_out, dim=0) if isinstance(pool_out, (list, tuple)) else pool_out
            ).to(inputs_embeds.device, inputs_embeds.dtype)
            img_mask_exp = image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            inputs_embeds = inputs_embeds.masked_scatter(img_mask_exp, image_features)
            return inputs_embeds

        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either `input_ids` or `inputs_embeds` must be provided.")
            inputs_embeds = self._decoder.embed_tokens(input_ids)
            text_cfg = _get_text_config(self.config)
            if _cfg_get(text_cfg, "normalize_embeddings", False) or getattr(
                self._decoder, "normalize_embeddings", False
            ):
                hidden_size = int(_cfg_get(text_cfg, "hidden_size"))
                inputs_embeds = inputs_embeds * math.sqrt(hidden_size)

        # Generic multimodal fallback
        if pixel_values is not None and hasattr(self.base_model, "get_image_features"):
            image_features = self.base_model.get_image_features(pixel_values)
            image_token_id = _cfg_get(self.config, "image_token_index", None) or _cfg_get(
                self.config, "image_token_id", None
            )
            if input_ids is not None and image_token_id is not None:
                special_image_mask = (input_ids == image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)
        return inputs_embeds

    def create_kv_cache(
        self,
        *,
        use_turboquant: bool = False,
        key_bits: int = 3,
        value_bits: int = 3,
        seed: int = 2026,
        use_triton: bool = True,
    ) -> Any:
        """Create the native KV cache (`TurboQuantDynamicCache`, `DynamicCache`, or `LastPassOnlyKVCache`)."""
        if use_turboquant:
            from architecture.turboquant_kv_cache import TurboQuantDynamicCache

            dec_cfg = getattr(self._decoder, "config", _get_text_config(self.config))
            return TurboQuantDynamicCache(
                config=dec_cfg,
                key_bits=key_bits,
                value_bits=value_bits,
                seed=seed,
                use_triton=use_triton,
            )
        if "cache" in self._layer_sig_params:
            try:
                from transformers.cache_utils import DynamicCache

                dec_cfg = getattr(self._decoder, "config", _get_text_config(self.config))
                return DynamicCache(config=dec_cfg)
            except Exception:
                pass
        return LastPassOnlyKVCache()

    def _compute_position_embeddings(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
    ) -> dict[str, Any]:
        """Compute rotary position embeddings (supporting Gemma-4 Unified per-layer-type RoPE)."""
        pos_map: dict[str, Any] = {}
        if hasattr(self._decoder, "rotary_emb"):
            unique_types = list(getattr(self._decoder, "unique_layer_types", set(self.layout.layer_types)))
            try:
                for lt in unique_types:
                    pos_map[lt] = self._decoder.rotary_emb(hidden_states, position_ids, lt)
                return pos_map
            except TypeError:
                pos_map["full_attention"] = self._decoder.rotary_emb(hidden_states, position_ids)
        if hasattr(self._decoder, "rotary_emb_local"):
            pos_map["sliding_attention"] = self._decoder.rotary_emb_local(hidden_states, position_ids)
        return pos_map

    def _prepare_attention_mask(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | dict[str, Any] | None,
        position_ids: torch.LongTensor,
        cache: Any,
        mm_token_type_ids: torch.LongTensor | None = None,
    ) -> torch.Tensor | dict[str, Any] | None:
        """Build exact `{'full_attention': ..., 'sliding_attention': ...}` masks for Gemma-4 Unified."""
        if isinstance(attention_mask, dict):
            return attention_mask
        if "cache" in self._layer_sig_params:
            try:
                from transformers.masking_utils import (
                    create_causal_mask,
                    create_masks_for_generate,
                    create_sliding_window_causal_mask,
                )

                dec_cfg = getattr(self._decoder, "config", _get_text_config(self.config))
                mask_kwargs: dict[str, Any] = {
                    "config": dec_cfg,
                    "inputs_embeds": hidden_states,
                    "attention_mask": attention_mask,
                    "cache": cache,
                    "position_ids": position_ids,
                }
                if getattr(dec_cfg, "use_bidirectional_attention", None) == "vision":
                    block_sequence_ids = torch.full(
                        [*hidden_states.size()[:-1]], -1, device=hidden_states.device
                    )
                    if mm_token_type_ids is not None:
                        from transformers.models.gemma4_unified.modeling_gemma4_unified import (
                            get_block_sequence_ids_for_mask,
                        )

                        block_sequence_ids = get_block_sequence_ids_for_mask(
                            mm_token_type_ids, device=hidden_states.device
                        )
                    mask_kwargs["block_sequence_ids"] = block_sequence_ids
                    return create_masks_for_generate(**mask_kwargs)
                return {
                    "full_attention": create_causal_mask(**mask_kwargs),
                    "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                }
            except Exception:
                pass
        return attention_mask

    def _init_shared_kv_states(self) -> Any:
        if "shared_kv_states" not in self._layer_sig_params:
            return None
        try:
            from transformers.models.gemma4_unified.modeling_gemma4_unified import KVSharingDict

            return KVSharingDict()
        except Exception:
            return {}

    def _build_layer_kwargs(
        self,
        layer_idx: int,
        attention_mask: torch.Tensor | dict[str, Any] | None,
        position_ids: torch.LongTensor,
        past_key_value: Any,
        use_cache: bool,
        cache_position: torch.LongTensor,
        position_embeddings_map: dict[str, Any],
        shared_kv_states: Any = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        lt = self.layout.layer_types[layer_idx]
        if "attention_mask" in self._layer_sig_params:
            if isinstance(attention_mask, dict):
                kwargs["attention_mask"] = attention_mask.get(lt)
            else:
                kwargs["attention_mask"] = attention_mask
        if "position_ids" in self._layer_sig_params:
            kwargs["position_ids"] = position_ids
        if "cache" in self._layer_sig_params:
            kwargs["cache"] = past_key_value
        elif "past_key_value" in self._layer_sig_params:
            kwargs["past_key_value"] = past_key_value
        elif "past_key_values" in self._layer_sig_params:
            kwargs["past_key_values"] = past_key_value
        if "shared_kv_states" in self._layer_sig_params:
            kwargs["shared_kv_states"] = shared_kv_states
        if "use_cache" in self._layer_sig_params:
            kwargs["use_cache"] = use_cache
        if "cache_position" in self._layer_sig_params:
            kwargs["cache_position"] = cache_position
        if "position_embeddings" in self._layer_sig_params and position_embeddings_map:
            pe = position_embeddings_map.get(lt) or next(iter(position_embeddings_map.values()))
            kwargs["position_embeddings"] = pe
        return kwargs

    def _run_layer_range(
        self,
        start_idx: int,
        end_idx: int,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | dict[str, Any] | None,
        position_ids: torch.LongTensor,
        past_key_value: Any,
        use_cache: bool,
        cache_position: torch.LongTensor,
        position_embeddings_map: dict[str, Any],
        shared_kv_states: Any = None,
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
                shared_kv_states=shared_kv_states,
            )
            if self._gradient_checkpointing and self.training and not use_cache:
                def _custom_forward(hs: torch.Tensor, _layer: nn.Module = layer, _kw: dict[str, Any] = layer_kwargs) -> torch.Tensor:
                    return _extract_layer_hidden(_layer(hs, **_kw))

                hidden_states = torch.utils.checkpoint.checkpoint(
                    _custom_forward, hidden_states, use_reentrant=False
                )
            else:
                hidden_states = _extract_layer_hidden(layer(hidden_states, **layer_kwargs))
        return hidden_states

    def _compute_lm_loss(self, logits: torch.Tensor, labels: torch.LongTensor) -> torch.Tensor:
        if hasattr(self.base_model, "loss_function"):
            vocab_size = int(_cfg_get(_get_text_config(self.config), "vocab_size", logits.size(-1)))
            return self.base_model.loss_function(logits, labels, vocab_size)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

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
    ) -> CausalLMOutputWithPast | VME1LoopOutput:
        active_use_cache = bool(use_cache) if use_cache is not None else False
        if active_use_cache and past_key_values is None:
            past_key_values = self.create_kv_cache()

        hidden_states = self._prepare_multimodal_embeddings(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            **kwargs,
        )
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device

        past_seen = 0
        if past_key_values is not None and hasattr(past_key_values, "get_seq_length"):
            past_seen = int(past_key_values.get_seq_length(0))

        cache_position = torch.arange(past_seen, past_seen + seq_len, device=device, dtype=torch.long)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)

        prepared_mask = self._prepare_attention_mask(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=past_key_values if active_use_cache else None,
            mm_token_type_ids=kwargs.get("mm_token_type_ids"),
        )
        pos_emb_map = self._compute_position_embeddings(hidden_states, position_ids)
        shared_kv_states = self._init_shared_kv_states()

        # ------------------------------------------------------------------
        # Block 1: Prelude (12 layers, 1 pass — commits KV normally)
        # ------------------------------------------------------------------
        p_start, p_end = self.layout.prelude_range
        hidden_states = self._run_layer_range(
            p_start,
            p_end,
            hidden_states,
            attention_mask=prepared_mask,
            position_ids=position_ids,
            past_key_value=past_key_values if active_use_cache else None,
            use_cache=active_use_cache,
            cache_position=cache_position,
            position_embeddings_map=pos_emb_map,
            shared_kv_states=shared_kv_states,
        )

        # ------------------------------------------------------------------
        # Block 2: Core (24 layers, 1 or 2 passes with Zero-Init Residual Gate)
        # ------------------------------------------------------------------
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

        # Pass 1: if we might run Pass 2 (either fixed num_loops >= 2 or adaptive gate enabled),
        # isolate Pass 1 Core KV states in a dedicated `_vme_pass1_core_cache` attached to
        # `past_key_values` so Pass 1 (raw Prelude scale) NEVER attends to Pass 2's
        # `loop_transition_norm`-scaled K/V during multi-step autoregressive decoding.
        might_run_pass2 = (requested_loops >= 2) or adaptive_on
        if active_use_cache and might_run_pass2:
            pass1_cache = getattr(past_key_values, "_vme_pass1_core_cache", None)
            if pass1_cache is None:
                if hasattr(past_key_values, "turboquant_key_bits"):
                    pass1_cache = self.create_kv_cache(
                        use_turboquant=True,
                        key_bits=int(past_key_values.turboquant_key_bits),
                        value_bits=int(past_key_values.turboquant_value_bits),
                        seed=int(getattr(past_key_values, "turboquant_seed", 2026)) + 50021,
                    )
                else:
                    pass1_cache = self.create_kv_cache()
                setattr(past_key_values, "_vme_pass1_core_cache", pass1_cache)
        else:
            pass1_cache = past_key_values if active_use_cache else None
        pass1_shared_kv = self._init_shared_kv_states() if might_run_pass2 else shared_kv_states
        h_pass1 = self._run_layer_range(
            c_start,
            c_end,
            hidden_states,
            attention_mask=prepared_mask,
            position_ids=position_ids,
            past_key_value=pass1_cache,
            use_cache=active_use_cache,
            cache_position=cache_position,
            position_embeddings_map=pos_emb_map,
            shared_kv_states=pass1_shared_kv,
        )

        gate_logits: torch.Tensor | None = None
        gate_probs: torch.Tensor | None = None
        routed_to_pass2: torch.Tensor | None = None
        h_pass2: torch.Tensor | None = None
        effective_loops = 1

        if adaptive_on and num_loops is None:
            cached_route = (
                getattr(past_key_values, "_vme_adaptive_routed_to_pass2", None)
                if (active_use_cache and past_key_values is not None and past_seen > 0)
                else None
            )
            if cached_route is not None and cached_route.shape[0] == batch_size:
                routed_to_pass2 = cached_route.to(device=device, dtype=torch.bool)
                run_pass2 = bool(routed_to_pass2.any().item())
            else:
                gate_logits, gate_probs = self.adaptive_gate(
                    h_pass1,
                    attention_mask=attention_mask,
                    pooling=self.loop_config.gate_pooling,
                )
                routed_to_pass2 = gate_probs >= self.loop_config.gate_threshold
                run_pass2 = bool(routed_to_pass2.any().item())
                if active_use_cache and past_key_values is not None and past_seen == 0:
                    setattr(past_key_values, "_vme_adaptive_routed_to_pass2", routed_to_pass2.detach())
        else:
            run_pass2 = requested_loops >= 2
            routed_to_pass2 = torch.full(
                (batch_size,), run_pass2, device=device, dtype=torch.bool
            )

        if run_pass2:
            # Pass 2: final Core pass -> commits KV directly into persistent `past_key_values`
            normed_h1 = self.loop_transition_norm(h_pass1)
            core_pass2_out = self._run_layer_range(
                c_start,
                c_end,
                normed_h1,
                attention_mask=prepared_mask,
                position_ids=position_ids,
                past_key_value=past_key_values if active_use_cache else None,
                use_cache=active_use_cache,
                cache_position=cache_position,
                position_embeddings_map=pos_emb_map,
                shared_kv_states=shared_kv_states,
            )
            gate_scale = torch.tanh(self.loop_alpha).to(dtype=h_pass1.dtype)
            candidate_h2 = h_pass1 + gate_scale * (core_pass2_out - h_pass1)

            if adaptive_on and num_loops is None and not bool(routed_to_pass2.all().item()):
                # Per-sample selective blend: System 1 items keep exact h_pass1
                mask_3d = routed_to_pass2.view(batch_size, 1, 1).to(dtype=h_pass1.dtype)
                h_core_out = mask_3d * candidate_h2 + (1.0 - mask_3d) * h_pass1
            else:
                h_core_out = candidate_h2
            h_pass2 = h_core_out
            effective_loops = 2
        else:
            # System 1 early exit: if Pass 1 used an ephemeral cache because adaptive_on was True,
            # commit Pass 1's scratch K/V into the persistent cache now.
            if active_use_cache and might_run_pass2 and past_key_values is not None:
                self._commit_ephemeral_core_cache(c_start, c_end, pass1_cache, past_key_values)
            h_core_out = h_pass1

        # ------------------------------------------------------------------
        # Block 3: Coda (12 layers, 1 pass — commits KV & preserves Shared KV)
        # ------------------------------------------------------------------
        d_start, d_end = self.layout.coda_range
        h_final = self._run_layer_range(
            d_start,
            d_end,
            h_core_out,
            attention_mask=prepared_mask,
            position_ids=position_ids,
            past_key_value=past_key_values if active_use_cache else None,
            use_cache=active_use_cache,
            cache_position=cache_position,
            position_embeddings_map=pos_emb_map,
            shared_kv_states=shared_kv_states,
        )

        if hasattr(self._decoder, "norm") and self._decoder.norm is not None:
            h_final = self._decoder.norm(h_final)

        logits = self._lm_head(h_final)
        final_logit_softcapping = _cfg_get(_get_text_config(self.config), "final_logit_softcapping", None)
        if final_logit_softcapping is not None:
            cap = float(final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap

        loss = self._compute_lm_loss(logits, labels) if labels is not None else None

        if return_loop_diagnostics:
            return VME1LoopOutput(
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
                    # Slice only newly appended tokens
                    prev_len = (
                        persistent_cache.get_seq_length(idx)
                        if hasattr(persistent_cache, "get_seq_length")
                        else 0
                    )
                    persistent_cache.update(k_full[..., prev_len:, :], v_full[..., prev_len:, :], idx)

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
        """Set exact requires_grad masks for each stage of the VME-1.0 pipeline."""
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
            p.numel()
            for idx in range(c_start, c_end)
            for p in self._decoder.layers[idx].parameters()
        )
        core_trainable = sum(
            p.numel()
            for idx in range(c_start, c_end)
            for p in self._decoder.layers[idx].parameters()
            if p.requires_grad
        )
        gate_total = sum(p.numel() for p in self.adaptive_gate.parameters())
        gate_trainable = sum(
            p.numel() for p in self.adaptive_gate.parameters() if p.requires_grad
        )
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

    def save_vme_checkpoint(self, save_dir: str | Path) -> Path:
        """Persist base_model weights plus VME loop metadata and extra modules."""
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        if hasattr(self.base_model, "save_pretrained"):
            self.base_model.save_pretrained(out)
        else:
            torch.save(self.base_model.state_dict(), out / "base_model.pt")
        self.loop_config.save_json(out / "vme_loop_config.json")
        (out / "layout_report.json").write_text(
            json.dumps(self.layout.to_dict(), indent=2), encoding="utf-8"
        )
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
        """Load saved loop_alpha, loop_transition_norm, and adaptive_gate weights (prefers safetensors)."""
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

    @classmethod
    def from_base_pretrained(
        cls,
        base_model_id: str = "google/gemma-4-12B",
        loop_config: VME1LoopConfig | None = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: str | dict[str, Any] | None = "auto",
        attn_implementation: str = "sdpa",
        **hf_kwargs: Any,
    ) -> "VME1LoopForConditionalGeneration":
        """Load `google/gemma-4-12B` Base from Hugging Face and wrap as VME-1.0."""
        cfg = loop_config or VME1LoopConfig(base_model_id=base_model_id)
        cfg.base_model_id = base_model_id
        cfg.validate_base_model_id()

        from transformers import AutoConfig, AutoModelForCausalLM

        hf_config = AutoConfig.from_pretrained(base_model_id, **hf_kwargs)
        # Validate layout BEFORE loading 24GB weights into GPU VRAM
        inspect_gemma4_layout(
            hf_config,
            prelude_layers=cfg.prelude_layers,
            core_layers=cfg.core_layers,
            coda_layers=cfg.coda_layers,
            enforce_shared_kv_boundary=cfg.enforce_shared_kv_boundary,
        )

        try:
            from transformers import AutoModelForImageTextToText

            base_model = AutoModelForImageTextToText.from_pretrained(
                base_model_id,
                torch_dtype=torch_dtype,
                device_map=device_map,
                attn_implementation=attn_implementation,
                **hf_kwargs,
            )
        except Exception:
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                torch_dtype=torch_dtype,
                device_map=device_map,
                attn_implementation=attn_implementation,
                **hf_kwargs,
            )

        return cls(base_model=base_model, loop_config=cfg)

    @classmethod
    def from_vme_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: str | dict[str, Any] | None = "auto",
        attn_implementation: str = "sdpa",
        **hf_kwargs: Any,
    ) -> "VME1LoopForConditionalGeneration":
        """Reload a previously saved VME-1.0 checkpoint directory."""
        ckpt_path = Path(checkpoint_dir)
        loop_cfg = VME1LoopConfig.from_json(ckpt_path / "vme_loop_config.json")
        loop_cfg_copy = copy.deepcopy(loop_cfg)
        loop_cfg_copy.forbid_instruct_base = False
        model = cls.from_base_pretrained(
            base_model_id=str(ckpt_path),
            loop_config=loop_cfg_copy,
            torch_dtype=torch_dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
            **hf_kwargs,
        )
        model.loop_config = loop_cfg
        model.load_vme_modules(ckpt_path)
        return model

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def set_num_passes(self, num_passes: int) -> None:
        self.loop_config.default_num_loops = max(1, min(int(num_passes), self.loop_config.max_loops))

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: str | dict[str, Any] | None = "auto",
        attn_implementation: str = "sdpa",
        **hf_kwargs: Any,
    ) -> "VME1LoopForConditionalGeneration":
        """HF-compatible loader supporting both VME checkpoint directories and base model IDs."""
        ckpt_path = Path(pretrained_model_name_or_path)
        if (ckpt_path / "vme_loop_config.json").exists():
            return cls.from_vme_checkpoint(
                ckpt_path,
                torch_dtype=torch_dtype,
                device_map=device_map,
                attn_implementation=attn_implementation,
                **hf_kwargs,
            )
        return cls.from_base_pretrained(
            base_model_id=str(pretrained_model_name_or_path),
            torch_dtype=torch_dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
            **hf_kwargs,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.0,
        pad_token_id: int | None = None,
        eos_token_id: int | list[int] | None = None,
        num_loops: int | None = None,
        use_adaptive_gate: bool | None = None,
        use_turboquant: bool = False,
        turboquant_key_bits: int = 3,
        turboquant_value_bits: int = 3,
        turboquant_use_triton: bool = True,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> torch.LongTensor:
        """Autoregressive decoding using native Last-Pass-Only KV Cache."""
        device = self.device
        cur_ids = input_ids.to(device)
        eos_ids: set[int] = set()
        raw_eos = eos_token_id if eos_token_id is not None else getattr(self.config, "eos_token_id", None)
        if raw_eos is None and hasattr(self.config, "text_config"):
            raw_eos = getattr(self.config.text_config, "eos_token_id", None)
        if isinstance(raw_eos, int):
            eos_ids.add(raw_eos)
        elif isinstance(raw_eos, (list, tuple)):
            eos_ids.update(int(x) for x in raw_eos)
        if pad_token_id is not None and not eos_ids:
            eos_ids.add(int(pad_token_id))

        active_loops = self.loop_config.default_num_loops if num_loops is None else int(num_loops)
        past_kv = (
            past_key_values
            if past_key_values is not None
            else self.create_kv_cache(
                use_turboquant=use_turboquant,
                key_bits=turboquant_key_bits,
                value_bits=turboquant_value_bits,
                use_triton=turboquant_use_triton,
            )
        )
        kwargs.pop("use_cache", None)
        kwargs.pop("min_new_tokens", None)
        for step in range(int(max_new_tokens)):
            step_in = cur_ids if step == 0 else cur_ids[:, -1:]
            step_kwargs = kwargs if step == 0 else {}
            out = self.forward(
                input_ids=step_in,
                past_key_values=past_kv,
                use_cache=True,
                num_loops=None if use_adaptive_gate else active_loops,
                use_adaptive_gate=use_adaptive_gate,
                **step_kwargs,
            )
            past_kv = out.past_key_values
            logits = out.logits[:, -1, :]
            if do_sample and temperature > 0.0:
                probs = F.softmax(logits.float() / float(temperature), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            cur_ids = torch.cat([cur_ids, next_tok], dim=-1)
            if cur_ids.size(0) == 1 and int(next_tok.item()) in eos_ids:
                break
        return cur_ids


# ==============================================================================
# Synthetic Gemma-4-Compatible Backbone for Offline Mathematical Verification
# ==============================================================================


@dataclass
class SyntheticGemma4Config:
    """Mimics `google/gemma-4-12B` multimodal config with alternating attention & Shared KV tail."""

    vocab_size: int = 512
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 48
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-6
    num_kv_shared_layers: int = 12
    layer_types: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.layer_types:
            types: list[str] = []
            shared_start = self.num_hidden_layers - self.num_kv_shared_layers
            for i in range(self.num_hidden_layers):
                base_type = "full_attention" if (i + 1) % 6 == 0 else "sliding_attention"
                if i >= shared_start:
                    types.append(f"{base_type}_kv_shared")
                else:
                    types.append(base_type)
            self.layer_types = types


class _SyntheticDecoderLayer(nn.Module):
    """Minimal multi-head causal attention + SwiGLU MLP decoder block with KV cache support."""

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

        # Causal mask supporting prefix cache lengths
        if q_len > 1:
            past_len = kv_len - q_len
            causal = torch.triu(
                torch.full((q_len, kv_len), float("-inf"), device=scores.device, dtype=scores.dtype),
                diagonal=past_len + 1,
            )
            scores = scores + causal.unsqueeze(0).unsqueeze(0)

        attn_probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_out = torch.matmul(attn_probs, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        hidden_states = residual + self.o_proj(attn_out)

        residual = hidden_states
        mlp_in = self.post_attention_layernorm(hidden_states)
        mlp_out = self.down_proj(F.silu(self.gate_proj(mlp_in)) * self.up_proj(mlp_in))
        hidden_states = residual + mlp_out
        return (hidden_states,)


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
    """Exact 48-layer (or configurable) Gemma-4-compatible model for offline math verification."""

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
