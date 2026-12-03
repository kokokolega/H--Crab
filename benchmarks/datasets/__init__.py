"""Dataset registry + unified loader entry point.

Usage::

    from benchmarks.datasets import load_dataset
    convs = load_dataset("locomo", limit=40, seed=0)
    convs = load_dataset("longmemeval_oracle", full=True)

Every loader returns a ``List[Conversation]`` (see :mod:`.schema`) so the rest of
the suite is dataset-agnostic.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

from . import golden, locomo, longmemeval
from ._io import RAW_DIR, DatasetUnavailable, download, load_json_cached
from .schema import (
    ABSTENTION_CATEGORIES,
    CATEGORIES,
    Conversation,
    Question,
    Session,
    Turn,
)

#: dataset name -> loader callable
REGISTRY: Dict[str, Callable[..., List[Conversation]]] = {
    "locomo": locomo.load,
    "longmemeval_oracle": lambda **kw: longmemeval.load(split="longmemeval_oracle", **kw),
    "longmemeval_s": lambda **kw: longmemeval.load(split="longmemeval_s", **kw),
    "longmemeval_m": lambda **kw: longmemeval.load(split="longmemeval_m", **kw),
    "golden": golden.load,
}


def load_dataset(
    name: str,
    *,
    limit: Optional[int] = None,
    full: bool = False,
    seed: int = 0,
    allow_download: bool = True,
) -> List[Conversation]:
    """Load ``name`` into normalised conversations.

    ``limit`` selects a deterministic subset (fast smoke runs); ``full=True``
    keeps everything.
    """
    key = (name or "").strip().lower()
    if key not in REGISTRY:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(REGISTRY)}")
    return REGISTRY[key](limit=limit, full=full, seed=seed, allow_download=allow_download)


__all__ = [
    "REGISTRY",
    "load_dataset",
    "locomo",
    "longmemeval",
    "golden",
    "RAW_DIR",
    "DatasetUnavailable",
    "download",
    "load_json_cached",
    "CATEGORIES",
    "ABSTENTION_CATEGORIES",
    "Conversation",
    "Question",
    "Session",
    "Turn",
]
