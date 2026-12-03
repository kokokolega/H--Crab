"""Session wrapper around :class:`NeuralHCrabEngine` for chat runtimes.

``NeuralHCrabSession`` turns the raw engine into a drop-in *chat memory* object
for one conversation (or one user):

* :meth:`prepare_prompt`  -- compile a bounded ``ContextPacket`` and wrap it in
  a strict grounding prompt, asserting the zero-token invariant and the context
  budget before returning.
* :meth:`record_turn`     -- ingest the user turn (mutates belief state) and the
  assistant reply (read-only episodic log only).

The wrapper owns one SQLite database per session, so two sessions never share
belief state. It is safe to use as a context manager::

    with NeuralHCrabSession("data/sessions/u1.db") as session:
        prompt = session.prepare_prompt("Where does Alice live?")
        session.record_turn("Where does Alice live?", "...")

Guarantee: **zero external LLM API calls**. ``engine.token_ledger`` is asserted
to stay at ``0`` on every public call.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

from ..config.settings import Settings, estimate_token_count
from ..omni.verifier import ClaimVerifier
from .engine import NeuralHCrabEngine

# --------------------------------------------------------------------------- #
# Grounding contract handed to the downstream generator
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "You are a precise, honest assistant grounded in a persistent MEMORY block. "
    "Answer the user's message using ONLY that MEMORY block; never invent facts. "
    "Rules: "
    "(1) Trust the current ACTIVE state. Values marked SUPERSEDED or RETRACTED are "
    "no longer valid -- never report them as the current value. "
    "(2) If MEMORY marks a belief DISPUTED or lists conflicting values, say "
    "explicitly that it is disputed/uncertain and present the alternatives -- never "
    "silently choose one. "
    "(3) Obey every declared constraint. A predicate declared 'functional' has a "
    "single valid object; never assert two values for it. "
    "(4) When asked to total or aggregate numbers, compute the sum exactly from the "
    "listed values: include every ACTIVE item, exclude SUPERSEDED/RETRACTED ones, "
    "and show the arithmetic. "
    "(5) If the answer is not in MEMORY, say you do not know. Answer concisely."
)


def build_prompt(memory: str, user_message: str) -> str:
    """Assemble the full generator prompt from a memory block + user message."""
    return f"{SYSTEM_PROMPT}\n\n{memory}\n\n### QUESTION\n{user_message}\n\n### ANSWER:"


class NeuralHCrabSession:
    """A single-conversation facade over :class:`NeuralHCrabEngine`."""

    def __init__(self, db_path: str, max_context_tokens: int = 1500) -> None:
        if not db_path:
            raise ValueError("db_path is required for session isolation")
        self.db_path = str(db_path)
        self.max_context_tokens = int(max_context_tokens)

        settings = Settings.from_env()
        settings.db_path = self.db_path
        settings.max_context_tokens = self.max_context_tokens
        self.engine = NeuralHCrabEngine(settings=settings)
        # Re-entrant so callers (e.g. a web server threadpool) can serialise
        # access to this session's SQLite connection without deadlocks.
        self._lock = threading.RLock()
        self._closed = False

    # ------------------------------------------------------------------ #
    @property
    def token_ledger(self) -> int:
        return self.engine.token_ledger

    @property
    def backend_name(self) -> str:
        return self.engine.backend_name

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "db_path": self.db_path,
                "max_context_tokens": self.max_context_tokens,
                **self.engine.stats(),
            }

    # ------------------------------------------------------------------ #
    def _check_invariants(self, *, context_tokens: int) -> None:
        ledger = self.engine.token_ledger
        if ledger != 0:
            raise RuntimeError(f"zero-token invariant violated: token_ledger={ledger}")
        if context_tokens > self.max_context_tokens:
            raise RuntimeError(
                f"context budget violated: {context_tokens} > {self.max_context_tokens}"
            )

    # ------------------------------------------------------------------ #
    def _request_ledger(self, packet: Any, prompt: str) -> Dict[str, Any]:
        """Accurate per-request token ledger (item 6).

        ``external_llm_tokens`` stays pinned at ``0`` (the engine's core
        invariant) while every *internal* count -- memory, system prompt, the
        assembled prompt and each zone -- is filled in with real values rather
        than a placeholder zero.
        """
        memory_tokens = int(packet.token_estimate)
        return {
            "external_llm_tokens": self.engine.token_ledger,
            "memory_tokens": memory_tokens,
            "system_tokens": estimate_token_count(SYSTEM_PROMPT),
            "prompt_tokens": estimate_token_count(prompt),
            "zones": {
                "a": estimate_token_count(packet.zone_a_identity or ""),
                "b": estimate_token_count(packet.zone_b_evidence or ""),
                "c": estimate_token_count(packet.zone_c_episodic or ""),
            },
            "max_context_tokens": self.max_context_tokens,
            "budget_remaining": max(0, self.max_context_tokens - memory_tokens),
        }

    # ------------------------------------------------------------------ #
    def prepare_prompt(self, user_message: str) -> Dict[str, Any]:
        """Compile a bounded context packet and wrap it in a grounding prompt.

        Returns a plain ``dict`` (JSON-serialisable) with the system prompt, the
        rendered MEMORY block, the raw user message, the assembled ``prompt``,
        the token accounting, the accurate per-request ``ledger`` and the full
        packet payload.
        """
        with self._lock:
            packet = self.engine.query_context(user_message, max_tokens=self.max_context_tokens)
            context_tokens = int(packet.token_estimate)
            self._check_invariants(context_tokens=context_tokens)
            memory = packet.rendered
            prompt = build_prompt(memory, user_message)
            ledger = self._request_ledger(packet, prompt)
            zones = {
                "a": len([ln for ln in (packet.zone_a_identity or "").splitlines() if ln.strip()]),
                "b": len([ln for ln in (packet.zone_b_evidence or "").splitlines() if ln.strip()]),
                "c": len([ln for ln in (packet.zone_c_episodic or "").splitlines() if ln.strip()]),
            }
            self.engine._record_trace("context", {
                "kind": "context", "query": (user_message or "")[:200],
                "context_tokens": context_tokens, "retrieved_zones": zones,
                "token_ledger": ledger,
            }, session=self.db_path)
            return {
                "system": SYSTEM_PROMPT,
                "memory": memory,
                "user": user_message,
                "prompt": prompt,
                "context_tokens": context_tokens,
                "max_context_tokens": self.max_context_tokens,
                "token_ledger": self.engine.token_ledger,
                "ledger": ledger,
                "packet": packet.to_dict(),
            }

    # ------------------------------------------------------------------ #
    def verify_reply(self, user_message: str, reply: str) -> Dict[str, Any]:
        """Post-generation claim verification (item 5).

        Decomposes a generated answer into atomic claims and checks each against
        the *retrieved evidence* for ``user_message`` (quote/span matching,
        arithmetic consistency, AST/structural checks). Returns the report plus
        a ``guarded_reply`` (the answer annotated when unsupported claims were
        found) so the caller can flag or guard before final delivery.
        """
        with self._lock:
            packet = self.engine.query_context(user_message, max_tokens=self.max_context_tokens)
            context_tokens = int(packet.token_estimate)
            self._check_invariants(context_tokens=context_tokens)
            evidence = ClaimVerifier.evidence_texts(packet)
            report = self.engine.verifier.verify(reply or "", evidence)
            ledger = self._request_ledger(packet, build_prompt(packet.rendered, user_message))
            self.engine._record_trace("verify", {
                "kind": "verify", "context_tokens": context_tokens,
                **report.to_dict(), "token_ledger": ledger,
            }, session=self.db_path)
            return {
                "verification": report.to_dict(),
                "guarded_reply": self.engine.verifier.guard(reply or "", report),
                "context_tokens": context_tokens,
                "max_context_tokens": self.max_context_tokens,
                "token_ledger": self.engine.token_ledger,
                "ledger": ledger,
            }

    # ------------------------------------------------------------------ #
    def traces(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Recent structured request traces for this session (observability)."""
        with self._lock:
            return self.engine.store.recent_request_traces(limit)

    # ------------------------------------------------------------------ #
    def record_turn(self, user_message: str, assistant_reply: Optional[str] = None,
                    *, speaker: str = "user", valid_time: Optional[float] = None,
                    user_id: Optional[str] = None) -> Dict[str, Any]:
        """Persist a full turn.

        The user message is ingested with ``role="user"`` and therefore updates
        the belief graph. The assistant reply is ingested with
        ``role="assistant"``, which the engine treats as a strictly *read-only*
        episodic log -- it can never overwrite, supersede or contradict a
        user-stated fact. Both roles are, however, retained verbatim in the
        lossless raw vault.

        ``speaker`` names the person who uttered the turn and ``valid_time`` is
        the epoch-second *world* time the turn happened (e.g. the dataset session
        date). Both are threaded into the engine so an imported/backfilled
        conversation keeps its real speakers and event times rather than the
        ingest wall-clock -- which is what lets temporal and multi-hop questions
        resolve against the graph and the episodic lane.

        ``user_id`` is the ownership key enforced across storage, retrieval and
        cleanup; it defaults to ``"default"`` so single-tenant callers are
        unaffected.
        """
        with self._lock:
            user_result = self.engine.ingest_turn(
                user_message or "", speaker=speaker or "user", role="user",
                valid_time=valid_time, user_id=user_id,
            )
            assistant_result = None
            if assistant_reply:
                assistant_result = self.engine.ingest_turn(
                    assistant_reply, speaker="assistant", role="assistant",
                    valid_time=valid_time, user_id=user_id,
                )
            self._check_invariants(context_tokens=0)
            user_trace_ledger = dict((user_result.trace or {}).get("token_ledger", {}) or {})
            ledger = {"external_llm_tokens": self.engine.token_ledger, **user_trace_ledger}
            return {
                "user": user_result.to_dict(),
                "assistant": assistant_result.to_dict() if assistant_result else None,
                "token_ledger": self.engine.token_ledger,
                "ledger": ledger,
            }

    # ------------------------------------------------------------------ #
    def raw_turns(self, *, user_id: Optional[str] = None,
                  turn_ids: Optional[List[str]] = None,
                  session: Optional[str] = None,
                  limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Read turns verbatim from the lossless raw vault (owner-scoped)."""
        with self._lock:
            return self.engine.raw_vault.fetch(
                user_id=user_id, turn_ids=turn_ids, session=session, limit=limit
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.engine.close()

    def __enter__(self) -> "NeuralHCrabSession":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


__all__ = ["NeuralHCrabSession", "SYSTEM_PROMPT", "build_prompt"]
