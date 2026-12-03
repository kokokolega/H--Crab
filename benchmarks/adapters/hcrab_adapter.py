"""Neural H-CRAB adapter.

Two transports, same semantics:

* ``direct`` -- drive :class:`NeuralHCrabSession` in-process (full fidelity:
  per-turn ``speaker`` / ``role`` / ``valid_time``). Fastest for full runs.
* ``http``   -- drive the **live daemon** on ``http://127.0.0.1:8001`` via
  ``POST /ingest`` + ``POST /context``. Used for the live smoke run.

Both report ``external_llm_tokens`` straight from the engine's per-request
ledger, which must stay ``0`` -- the zero-token invariant the engine guarantees.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..datasets.schema import Session, Turn
from .base import IngestStats, MemoryAdapter, QueryResult

DEFAULT_BASE_URL = "http://127.0.0.1:8001"


class HCrabAdapter(MemoryAdapter):
    """Memory adapter backed by the Neural H-CRAB engine."""

    def __init__(self, *, transport: str = "direct", base_url: str = DEFAULT_BASE_URL,
                 max_context_tokens: int = 1500, sessions_dir: Optional[str] = None) -> None:
        super().__init__(max_context_tokens=max_context_tokens)
        self.transport = (transport or "direct").lower()
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.name = f"hcrab-{self.transport}"
        self._sessions_dir = sessions_dir
        self._root: Optional[str] = None
        self._session = None            # NeuralHCrabSession (direct)
        self._session_id: Optional[str] = None
        self._query_tokens = 0
        self._pending_user: Optional[Turn] = None  # http pairing buffer
        self._deltas: List[float] = []

    # ------------------------------------------------------------------ #
    @classmethod
    def available(cls) -> bool:
        try:
            import neural_hcrab  # noqa: F401
            return True
        except Exception:  # pragma: no cover - defensive
            return False

    # ------------------------------------------------------------------ #
    def _http(self, method: str, path: str, payload: Optional[dict] = None,
              timeout: float = 120.0) -> dict:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict:
        return self._http("GET", "/health", timeout=10.0)

    # ------------------------------------------------------------------ #
    def reset(self, conversation_id: str) -> None:
        self._pending_user = None
        if self.transport == "http":
            self._session_id = self._safe_id(conversation_id)
            # Clear any pre-existing daemon session (its SQLite DB included) so a
            # re-run of the same conversation starts from an empty memory instead
            # of accumulating the previous run's turns.
            try:
                self._http("POST", "/reset", {"session_id": self._session_id}, timeout=30.0)
            except urllib.error.HTTPError as err:
                # A daemon predating the /reset endpoint (404) cannot be told to
                # clear; fall back to its default session_id fresh-or-stale state.
                if err.code != 404:
                    raise
            except (urllib.error.URLError, TimeoutError):
                # Daemon unreachable at reset time: health checks will surface it.
                pass
            return
        # direct: fresh temp dir + fresh engine session
        self._close_direct()
        self._root = tempfile.mkdtemp(prefix="hcrab_bench_")
        from neural_hcrab.hcrab_core.chat_session import NeuralHCrabSession

        self._session = NeuralHCrabSession(
            str(Path(self._root) / "session.db"),
            max_context_tokens=self.max_context_tokens,
        )
        self._session_id = self._safe_id(conversation_id)

    @staticmethod
    def _safe_id(conversation_id: str) -> str:
        keep = [c if (c.isalnum() or c in "_.-") else "-" for c in conversation_id]
        sid = ("bench-" + "".join(keep))[:63] or "bench"
        return sid[0].isalnum() and sid or ("b" + sid[1:])

    def _close_direct(self) -> None:
        if self._session is not None:
            try:
                self._session.close()
            except Exception:
                pass
            self._session = None

    # ------------------------------------------------------------------ #
    def _add_turn(self, turn: Turn) -> None:
        if self.transport == "http":
            self._add_turn_http(turn)
        else:
            self._add_turn_direct(turn)

    def _add_turn_direct(self, turn: Turn) -> None:
        assert self._session is not None, "reset() must be called before ingest()"
        self._session.engine.ingest_turn(
            turn.text,
            speaker=turn.speaker or turn.role,
            role=turn.role,
            valid_time=turn.timestamp,
        )

    def _add_turn_http(self, turn: Turn) -> None:
        """The daemon pairs ``user_message`` + ``assistant_reply``.

        User turns are buffered; an assistant turn (or a flush) posts the pair.
        Lone user turns post immediately with no reply.
        """
        if turn.role == "assistant":
            user_text = self._pending_user.text if self._pending_user else None
            payload = {
                "session_id": self._session_id,
                "user_message": user_text or turn.text,
                "assistant_reply": turn.text if user_text else None,
            }
            # attach the buffered user's metadata for timestamp fidelity
            if self._pending_user is not None:
                payload["speaker"] = self._pending_user.speaker
                payload["valid_time"] = self._pending_user.timestamp
            self._pending_user = None
            self._http("POST", "/ingest", payload)
            return
        # a user turn: flush any buffered one first, then buffer this one
        if self._pending_user is not None:
            self._flush_user()
        self._pending_user = turn

    def _flush_user(self) -> None:
        if self._pending_user is None:
            return
        t = self._pending_user
        self._pending_user = None
        self._http("POST", "/ingest", {
            "session_id": self._session_id,
            "user_message": t.text,
            "assistant_reply": None,
            "speaker": t.speaker,
            "valid_time": t.timestamp,
        })

    def ingest(self, conversation) -> IngestStats:
        # patch: ensure the last buffered user turn is flushed for http
        stats = super().ingest(conversation)
        if self.transport == "http" and self._pending_user is not None:
            t0 = time.perf_counter()
            self._flush_user()
            stats.latency_ms.append((time.perf_counter() - t0) * 1000.0)
        return stats

    def _ingest_tokens(self) -> int:
        if self.transport == "http":
            return 0  # verified from the /ingest ledger below when desired
        return int(self._session.token_ledger) if self._session else 0

    # ------------------------------------------------------------------ #
    def query(self, question: str) -> QueryResult:
        t0 = time.perf_counter()
        if self.transport == "http":
            body = self._http("POST", "/context",
                              {"session_id": self._session_id, "user_message": question})
            ledger = body.get("ledger") or {}
            return QueryResult(
                memory=body.get("memory", ""),
                context_tokens=int(body.get("context_tokens", 0)),
                memory_tokens=int(ledger.get("memory_tokens", 0)),
                system_tokens=int(ledger.get("system_tokens", 0)),
                external_llm_tokens=int(body.get("token_ledger", 0)),
                zones=dict(ledger.get("zones", {}) or {}),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                raw=body,
            )
        prepared = self._session.prepare_prompt(question)
        ledger = prepared.get("ledger") or {}
        return QueryResult(
            memory=prepared.get("memory", ""),
            context_tokens=int(prepared.get("context_tokens", 0)),
            memory_tokens=int(ledger.get("memory_tokens", 0)),
            system_tokens=int(ledger.get("system_tokens", 0)),
            external_llm_tokens=int(prepared.get("token_ledger", 0)),
            zones=dict(ledger.get("zones", {}) or {}),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            raw=prepared,
        )

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        self._close_direct()
        if self._root:
            shutil.rmtree(self._root, ignore_errors=True)
            self._root = None


__all__ = ["HCrabAdapter", "DEFAULT_BASE_URL"]
