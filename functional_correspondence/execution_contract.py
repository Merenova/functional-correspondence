"""Small operational model-execution contract for cache-miss work."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

import torch

AttentionBackend = Literal["sdpa", "eager"]

_MODEL_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
_ATTENTION_BACKENDS = frozenset(("sdpa", "eager"))


@dataclass(frozen=True, slots=True)
class ModelExecutionContract:
    """Resolved operational numerics; it does not redefine the experiment."""

    model_dtype: torch.dtype
    attention_backend: AttentionBackend
    effect_contraction_dtype: torch.dtype = torch.float32

    def cache_identity(self) -> dict[str, str]:
        return {
            "model_dtype": _dtype_name(self.model_dtype),
            "attention_backend": self.attention_backend,
            "effect_contraction_dtype": _dtype_name(self.effect_contraction_dtype),
        }


def _dtype_name(dtype: torch.dtype) -> str:
    for name, candidate in _MODEL_DTYPES.items():
        if dtype is candidate:
            return name
    raise ValueError("model execution contract contains an unsupported dtype")


def model_execution_contract() -> ModelExecutionContract:
    """Resolve the default BF16/SDPA path or one explicit reference override."""

    dtype_name = os.environ.get("MC_MODEL_DTYPE", "bfloat16").strip().lower()
    attention_backend = os.environ.get("MC_ATTENTION_BACKEND", "sdpa").strip().lower()
    if dtype_name not in _MODEL_DTYPES or attention_backend not in _ATTENTION_BACKENDS:
        raise ValueError("model execution contract contains an unregistered value")
    return ModelExecutionContract(
        model_dtype=_MODEL_DTYPES[dtype_name],
        attention_backend=attention_backend,  # type: ignore[arg-type]
    )
