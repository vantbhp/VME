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


def resolve_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer `layers` ModuleList inside Mistral3 / Llama / Gemma / PEFT models."""
    candidates = [
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "layers"),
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
        self.loop_alpha = nn.Parameter(torch.tensor(float(loop_config.alpha_init), dtype=torch.float32))
        self.loop_transition_norm = _LoopedRMSNorm(hidden_size, eps=loop_config.rms_norm_eps)

        self._active_num_loops = int(loop_config.default_num_loops)
        self._in_extra_pass = False
        self._captured_core_kwargs: dict[str, Any] = {}
        self._hook_handles: list[Any] = []
        self._register_core_hooks(layers)

    def _register_core_hooks(self, layers: nn.ModuleList) -> None:
        # Capture layer call kwargs (attention_mask, position_embeddings, etc.) at Core entry
        def _pre_core_hook(_module: nn.Module, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if not self._in_extra_pass:
                self._captured_core_kwargs = dict(kwargs)

        # After the final Core layer finishes Pass 1, execute Pass 2..K over the exact same Core layers
        def _post_core_hook(_module: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
            if self._in_extra_pass or self._active_num_loops <= 1:
                return output

            is_tuple = isinstance(output, tuple)
            h_pass1 = output[0] if is_tuple else output
            rest = output[1:] if is_tuple else ()

            cur_layers = resolve_decoder_layers(self.base_model)
            # Reuse captured positional embeddings / attention mask, disabling KV cache mutation on extra pass
            pass_kwargs = dict(self._captured_core_kwargs)
            pass_kwargs.pop("past_key_value", None)
            pass_kwargs.pop("past_key_values", None)
            if "use_cache" in pass_kwargs:
                pass_kwargs["use_cache"] = False

            self._in_extra_pass = True
            try:
                h_cur = h_pass1
                gate = torch.tanh(self.loop_alpha).to(dtype=h_pass1.dtype, device=h_pass1.device)
                for _ in range(self._active_num_loops - 1):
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
        prev = self._active_num_loops
        self._active_num_loops = int(self.loop_config.default_num_loops if num_loops is None else num_loops)
        try:
            return self.base_model(*args, **kwargs)
        finally:
            self._active_num_loops = prev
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

    def load_loop_modules(self, ckpt_dir: str | Path) -> None:
        state = torch.load(Path(ckpt_dir) / "vme_loop_modules.pt", map_location="cpu", weights_only=True)
        self.loop_alpha.data.copy_(state["loop_alpha"].to(self.loop_alpha.device, dtype=self.loop_alpha.dtype))
        self.loop_transition_norm.load_state_dict(state["loop_transition_norm"])
