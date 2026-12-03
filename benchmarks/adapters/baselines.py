"""Naive baselines every memory system must beat to justify its complexity.

* :class:`BM25Adapter`        -- classic lexical top-k over raw turns, packed into the
  same token budget H-CRAB gets. Zero dependencies, zero LLM tokens.
* :class:`RecencyAdapter`     -- the most recent turns that fit the budget (what a
  plain chat app does with a truncated context window).
* :class:`LongContextAdapter` -- the "stuff the whole history into the model"
  baseline: every ingested turn, no retrieval and (by default) no token budget.
  It exists to price the alternative to a memory layer -- its context (and thus
  the reader's prompt cost) grows with the corpus.

All three render ``- turn <id> (<date>) <speaker>: "<text>"`` lines, the exact
shape the stub :class:`~benchmarks.readers.ExtractiveReader` parses, so all
systems share one reader and one judge.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

from ..datasets.schema import Turn
from .base import MemoryAdapter, QueryResult

_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def _tok(text: str) -> List[str]:
    return [w for w in _WORD.findall((text or "").lower()) if w]


def _est_tokens(text: str) -> int:
    from neural_hcrab.config.settings import estimate_token_count

    return int(estimate_token_count(text))


class _TurnStore(MemoryAdapter):
    """Shared turn storage + budget-aware rendering."""

    HEADER = "### MEMORY (baseline)"

    def __init__(self, *, max_context_tokens: int = 1500) -> None:
        super().__init__(max_context_tokens=max_context_tokens)
        self._turns: List[Turn] = []

    def reset(self, conversation_id: str) -> None:
        self._turns = []

    def _add_turn(self, turn: Turn) -> None:
        self._turns.append(turn)

    @staticmethod
    def _line(t: Turn) -> str:
        when = t.timestamp_raw or ""
        text = (t.text or "").replace("\n", " ").replace('"', "'")
        return f'- turn {t.dia_id or t.session_id} ({when}) {t.speaker or t.role}: "{text}"'

    def _pack(self, ordered: List[int], budget: Optional[int] = None) -> Tuple[str, int]:
        """Greedily take turn indices (in priority order) within the budget, then
        render chronologically.

        ``budget`` overrides ``self.max_context_tokens`` (``None`` keeps the
        default); a non-positive budget means "no limit" (used by the
        long-context baseline to include the whole history).
        """
        limit = self.max_context_tokens if budget is None else int(budget)
        cap = None if limit <= 0 else limit - _est_tokens(self.HEADER) - 8
        chosen: List[int] = []
        used = 0
        for i in ordered:
            cost = _est_tokens(self._line(self._turns[i])) + 1
            if cap is not None and used + cost > cap:
                continue
            chosen.append(i)
            used += cost
        chosen.sort()
        body = "\n".join(self._line(self._turns[i]) for i in chosen)
        return f"{self.HEADER}\n{body}", used


class BM25Adapter(_TurnStore):
    name = "bm25"

    def __init__(self, *, max_context_tokens: int = 1500, k1: float = 1.5, b: float = 0.75) -> None:
        super().__init__(max_context_tokens=max_context_tokens)
        self.k1, self.b = k1, b
        self._tf: List[Counter] = []
        self._len: List[int] = []
        self._df: Counter = Counter()

    def reset(self, conversation_id: str) -> None:
        super().reset(conversation_id)
        self._tf, self._len, self._df = [], [], Counter()

    def _add_turn(self, turn: Turn) -> None:
        super()._add_turn(turn)
        toks = _tok(f"{turn.speaker} {turn.text}")
        tf = Counter(toks)
        self._tf.append(tf)
        self._len.append(len(toks))
        for w in tf:
            self._df[w] += 1

    def query(self, question: str) -> QueryResult:
        t0 = time.perf_counter()
        n = len(self._turns)
        q = set(_tok(question))
        avg = (sum(self._len) / n) if n else 1.0
        scores: List[Tuple[float, int]] = []
        for i in range(n):
            s = 0.0
            tf, dl = self._tf[i], self._len[i]
            for w in q:
                f = tf.get(w, 0)
                if not f:
                    continue
                idf = math.log(1.0 + (n - self._df[w] + 0.5) / (self._df[w] + 0.5))
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / max(avg, 1e-9)))
            if s > 0:
                scores.append((s, i))
        scores.sort(key=lambda x: (-x[0], x[1]))
        memory, used = self._pack([i for _s, i in scores])
        return QueryResult(memory=memory, context_tokens=_est_tokens(memory), memory_tokens=used,
                           latency_ms=(time.perf_counter() - t0) * 1000.0)


class RecencyAdapter(_TurnStore):
    name = "recency"

    def query(self, question: str) -> QueryResult:
        t0 = time.perf_counter()
        memory, used = self._pack(list(range(len(self._turns) - 1, -1, -1)))
        return QueryResult(memory=memory, context_tokens=_est_tokens(memory), memory_tokens=used,
                           latency_ms=(time.perf_counter() - t0) * 1000.0)


class LongContextAdapter(_TurnStore):
    """The "no memory, just a long context window" baseline.

    Every ingested turn is placed in the prompt in chronological order -- no
    retrieval, no ranking and, by default, **no token budget**. ``cap_tokens``
    optionally bounds it (a realistic long-context window); ``0`` (the default)
    means "the whole history". This is the honest cost baseline a memory layer
    must justify itself against: its context, and the reader's prompt bill, grow
    linearly with the conversation.
    """

    name = "longcontext"
    HEADER = "### MEMORY (long-context baseline: full history)"

    def __init__(self, *, max_context_tokens: int = 1500, cap_tokens: int = 0) -> None:
        super().__init__(max_context_tokens=max_context_tokens)
        self.cap_tokens = int(cap_tokens)

    def query(self, question: str) -> QueryResult:
        t0 = time.perf_counter()
        # chronological order; a non-positive cap_tokens means "no limit".
        ordered = list(range(len(self._turns)))
        memory, used = self._pack(ordered, budget=self.cap_tokens)
        return QueryResult(memory=memory, context_tokens=_est_tokens(memory), memory_tokens=used,
                           latency_ms=(time.perf_counter() - t0) * 1000.0)


__all__ = ["BM25Adapter", "RecencyAdapter", "LongContextAdapter"]
