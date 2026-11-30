"""Neural H-CRAB -- Zero-Token Multilingual Bitemporal Hypergraph Memory Engine.

Public surface::

    from neural_hcrab import NeuralHCrabEngine, Settings

The engine performs *all* ingestion and retrieval without a single external
LLM API call. Perceived semantically via a pluggable multilingual neural
encoder (ONNX INT8 / PyTorch / deterministic hashed-ngram fallback) plus
trainable PyTorch heads living in ``neural_hcrab/models``.
"""

from __future__ import annotations

from typing import Any

from .config.settings import Settings, estimate_token_count, get_settings

__version__ = "1.0.0"

__all__ = [
    "Settings",
    "get_settings",
    "estimate_token_count",
    "NeuralHCrabEngine",
    "ContextPacket",
    "TurnResult",
    "__version__",
]


def __getattr__(name: str) -> Any:  # lazy so importing config stays cheap
    if name == "NeuralHCrabEngine":
        from .hcrab_core.engine import NeuralHCrabEngine

        return NeuralHCrabEngine
    if name in ("ContextPacket", "TurnResult", "Proposition", "Hyperedge", "EntitySpan"):
        from .hcrab_core import schemas

        return getattr(schemas, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
