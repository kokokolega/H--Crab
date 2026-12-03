"""Adapter registry."""

from __future__ import annotations

from typing import Any, Callable, Dict

from .base import IngestStats, MemoryAdapter, QueryResult, percentile


def _hcrab(**kw: Any) -> MemoryAdapter:
    from .hcrab_adapter import HCrabAdapter

    return HCrabAdapter(**kw)


def _bm25(**kw: Any) -> MemoryAdapter:
    from .baselines import BM25Adapter

    kw.pop("transport", None)
    kw.pop("base_url", None)
    return BM25Adapter(**kw)


def _recency(**kw: Any) -> MemoryAdapter:
    from .baselines import RecencyAdapter

    kw.pop("transport", None)
    kw.pop("base_url", None)
    return RecencyAdapter(**kw)


def _longcontext(**kw: Any) -> MemoryAdapter:
    from .baselines import LongContextAdapter

    kw.pop("transport", None)
    kw.pop("base_url", None)
    return LongContextAdapter(**kw)


#: system name -> factory(**kwargs). Add Mem0 / Zep adapters here.
REGISTRY: Dict[str, Callable[..., MemoryAdapter]] = {
    "hcrab": _hcrab,
    "bm25": _bm25,
    "recency": _recency,
    "longcontext": _longcontext,
}


def build_adapter(name: str, **kw: Any) -> MemoryAdapter:
    key = (name or "").strip().lower()
    if key not in REGISTRY:
        raise ValueError(f"unknown system {name!r}; choose from {sorted(REGISTRY)}")
    return REGISTRY[key](**kw)


__all__ = ["REGISTRY", "build_adapter", "MemoryAdapter", "IngestStats", "QueryResult", "percentile"]
