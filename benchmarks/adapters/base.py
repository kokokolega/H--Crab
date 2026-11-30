"""Pluggable memory-system adapter interface.

A benchmark run drives one :class:`MemoryAdapter` per system under test. The
interface is deliberately tiny and content-based so H-CRAB, Mem0 and Zep are all
exercised on the **same** conversations, the **same** token budget and the
**same** reader/judge:

* :meth:`MemoryAdapter.reset`  -- start a fresh isolated memory instance.
* :meth:`MemoryAdapter.ingest` -- add a conversation's sessions chronologically.
* :meth:`MemoryAdapter.query`  -- compile a bounded memory block for a question.

``external_llm_tokens`` is reported separately for ingestion and for query
compilation so H-CRAB's zero-token invariant (``0``) can be verified and
compared against token-spending systems.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..datasets.schema import Conversation, Session, Turn


def percentile(values: List[float], pct: float) -> float:
    """Nearest-rank percentile (``pct`` in ``[0, 100]``); ``0.0`` when empty."""
    if not values:
        return 0.0
    vs = sorted(values)
    if len(vs) == 1:
        return float(vs[0])
    k = (len(vs) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(vs) - 1)
    frac = k - lo
    return float(vs[lo] + (vs[hi] - vs[lo]) * frac)


@dataclass
class IngestStats:
    turns: int = 0
    sessions: int = 0
    failed_turns: int = 0
    latency_ms: List[float] = field(default_factory=list)
    external_llm_tokens: int = 0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turns": self.turns,
            "sessions": self.sessions,
            "failed_turns": self.failed_turns,
            "external_llm_tokens": self.external_llm_tokens,
            "ingest_latency_ms_p50": round(percentile(self.latency_ms, 50), 3),
            "ingest_latency_ms_p95": round(percentile(self.latency_ms, 95), 3),
            "notes": self.notes[:10],
        }


@dataclass
class QueryResult:
    memory: str = ""
    context_tokens: int = 0
    memory_tokens: int = 0
    system_tokens: int = 0
    external_llm_tokens: int = 0
    zones: Dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    raw: Dict[str, Any] = field(default_factory=dict)


class MemoryAdapter:
    """Base class for a memory system under test."""

    name = "adapter"

    def __init__(self, *, max_context_tokens: int = 1500) -> None:
        self.max_context_tokens = int(max_context_tokens)

    # -- lifecycle ----------------------------------------------------- #
    def reset(self, conversation_id: str) -> None:
        """Start a fresh, isolated memory instance for one conversation."""

    def close(self) -> None:
        """Release resources (temp dirs, sockets, ...)."""

    # -- ingest -------------------------------------------------------- #
    def _on_session_start(self, session: Session) -> None:
        pass

    def _add_turn(self, turn: Turn) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def ingest(self, conversation: Conversation) -> IngestStats:
        """Add every session turn-by-turn, timing each turn."""
        stats = IngestStats()
        for session in conversation.sessions:
            self._on_session_start(session)
            for turn in session.turns:
                t0 = time.perf_counter()
                try:
                    self._add_turn(turn)
                except Exception as err:  # keep the run going; record the failure
                    stats.failed_turns += 1
                    if len(stats.notes) < 10:
                        stats.notes.append(f"turn {turn.dia_id or turn.session_id}: {err}")
                stats.latency_ms.append((time.perf_counter() - t0) * 1000.0)
                stats.turns += 1
            stats.sessions += 1
        stats.external_llm_tokens = self._ingest_tokens()
        return stats

    def _ingest_tokens(self) -> int:
        return 0

    # -- query --------------------------------------------------------- #
    def query(self, question: str) -> QueryResult:  # pragma: no cover - abstract
        raise NotImplementedError

    # -- availability -------------------------------------------------- #
    @classmethod
    def available(cls) -> bool:
        """Whether this adapter can run in the current environment."""
        return True

    @classmethod
    def unavailable_reason(cls) -> str:
        return ""


__all__ = ["MemoryAdapter", "IngestStats", "QueryResult", "percentile"]
