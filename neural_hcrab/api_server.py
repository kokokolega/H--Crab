"""Lightweight local HTTP service for :class:`NeuralHCrabSession`.

Exposes a minimal, localhost-oriented JSON API so an external agent runtime or a
browser extension can drive the memory engine over HTTP:

* ``GET  /health``  -- liveness + backend/registry stats.
* ``POST /ingest``  -- record a (user, assistant) turn into a session.
* ``POST /context`` -- compile a grounded prompt for a user message.

Every ``session_id`` maps to its own SQLite database under
``data/sessions/{session_id}.db`` (configurable), so sessions never share belief
state. Session ids are validated to a filesystem-safe charset so a hostile id
can never escape the sessions directory.

Run locally::

    python -m neural_hcrab.api_server --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import re
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .hcrab_core.chat_session import NeuralHCrabSession
from .hcrab_core.raw_vault import normalize_user_id

# ``.../neural_hcrab/api_server.py`` -> repo root is ``.../``
_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SESSIONS_DIR = _REPO_ROOT / "data" / "sessions"

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _validate_user_id(user_id: Optional[str]) -> Optional[str]:
    """Boundary validation for the optional ownership key.

    Empty/absent -> ``None`` (single-tenant default). A malformed key is
    rejected with HTTP 400 instead of surfacing as an opaque 500 from the vault.
    """
    if user_id is None or not str(user_id).strip():
        return None
    try:
        return normalize_user_id(user_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))


# --------------------------------------------------------------------------- #
# Request / response models
# --------------------------------------------------------------------------- #
class IngestRequest(BaseModel):
    session_id: str = Field(..., description="Per-session / per-user identifier")
    user_message: str = Field(..., description="User turn (mutates belief state)")
    assistant_reply: Optional[str] = Field(
        None, description="Assistant reply (read-only episodic log)"
    )
    speaker: Optional[str] = Field(
        None, description="Speaker of the user turn (defaults to 'user')"
    )
    valid_time: Optional[float] = Field(
        None,
        description="Epoch-second *world* time the turn happened (e.g. a dataset "
        "session date); defaults to the ingest wall-clock when omitted.",
    )
    user_id: Optional[str] = Field(
        None,
        description="Ownership key for the raw vault (default 'default'); "
        "enforced across storage, retrieval and cleanup.",
    )


class ResetRequest(BaseModel):
    session_id: str = Field(..., description="Session to clear and reinitialise")
    user_id: Optional[str] = Field(
        None,
        description="When set, purge *only* that owner's raw turns + episode log "
        "from the live session instead of deleting the whole session DB.",
    )


class ResetResponse(BaseModel):
    session_id: str
    reset: bool
    removed: bool = Field(False, description="True when an existing session DB was deleted")
    purged: Dict[str, int] = Field(
        default_factory=dict, description="Rows removed when purging a single owner"
    )
    user_id: Optional[str] = Field(None, description="Owner-scoped reset target")


class IngestResponse(BaseModel):
    session_id: str
    user: Dict[str, Any]
    assistant: Optional[Dict[str, Any]] = None
    token_ledger: int
    ledger: Dict[str, Any] = Field(default_factory=dict)


class ContextRequest(BaseModel):
    session_id: str
    user_message: str


class ContextResponse(BaseModel):
    session_id: str
    system: str
    memory: str
    user: str
    prompt: str
    context_tokens: int
    max_context_tokens: int
    token_ledger: int
    ledger: Dict[str, Any] = Field(default_factory=dict)
    packet: Dict[str, Any]


class VerifyRequest(BaseModel):
    session_id: str
    user_message: str
    reply: str


class VerifyResponse(BaseModel):
    session_id: str
    verification: Dict[str, Any]
    guarded_reply: str
    context_tokens: int
    max_context_tokens: int
    token_ledger: int
    ledger: Dict[str, Any] = Field(default_factory=dict)


class TracesResponse(BaseModel):
    session_id: str
    traces: List[Dict[str, Any]]


class RawTurnsResponse(BaseModel):
    session_id: str
    user_id: Optional[str] = None
    count: int
    turns: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    backend: str
    active_sessions: int
    max_sessions: int
    default_max_context_tokens: int
    sessions_dir: str


# --------------------------------------------------------------------------- #
# Session registry (bounded, thread-safe)
# --------------------------------------------------------------------------- #
class SessionRegistry:
    """Lazily-created, LRU-bounded map of ``session_id -> NeuralHCrabSession``."""

    def __init__(
        self,
        sessions_dir: Path,
        *,
        max_context_tokens: int = 1500,
        max_sessions: int = 128,
    ) -> None:
        self.sessions_dir = Path(sessions_dir)
        self.max_context_tokens = int(max_context_tokens)
        self.max_sessions = int(max_sessions)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._items: "OrderedDict[str, NeuralHCrabSession]" = OrderedDict()

    @staticmethod
    def validate(session_id: str) -> str:
        """Reject ids that are not filesystem-safe (blocks path traversal)."""
        sid = (session_id or "").strip()
        if not _SESSION_ID_RE.match(sid) or ".." in sid:
            raise HTTPException(status_code=400, detail="invalid session_id")
        return sid

    def db_path(self, session_id: str) -> Path:
        return self.sessions_dir / f"{session_id}.db"

    def get(self, session_id: str) -> NeuralHCrabSession:
        with self._lock:
            session = self._items.get(session_id)
            if session is None:
                session = NeuralHCrabSession(
                    str(self.db_path(session_id)), max_context_tokens=self.max_context_tokens
                )
                self._items[session_id] = session
                while len(self._items) > self.max_sessions:
                    _old_id, old = self._items.popitem(last=False)
                    old.close()
            else:
                self._items.move_to_end(session_id)
            return session

    def count(self) -> int:
        with self._lock:
            return len(self._items)

    def reset(self, session_id: str) -> bool:
        """Close and evict a session, then delete its SQLite DB (WAL + SHM too).

        Without this a benchmark re-run reuses ``data/sessions/<id>.db`` and
        *accumulates* turns from the previous run, contaminating memory. Returns
        ``True`` when an on-disk database actually existed and was removed.
        """
        with self._lock:
            session = self._items.pop(session_id, None)
            if session is not None:
                try:
                    session.close()
                except Exception:  # pragma: no cover - defensive
                    pass
            removed = False
            base = self.db_path(session_id)
            for suffix in ("", "-wal", "-shm"):
                p = base.with_name(base.name + suffix)
                try:
                    if p.exists():
                        p.unlink()
                        removed = True
                except OSError:  # pragma: no cover - defensive
                    pass
        return removed

    def purge_user(self, session_id: str, user_id: str) -> Dict[str, int]:
        """Owner-scoped cleanup: delete one ``user_id``'s raw turns + episode log.

        Unlike :meth:`reset` (which deletes the whole session DB), this leaves
        other owners' data in the same session untouched. Returns the rows
        removed; an unknown session with no on-disk DB removes nothing.
        """
        with self._lock:
            session = self._items.get(session_id)
            if session is None:
                base = self.db_path(session_id)
                if not base.exists():
                    return {"raw_vault": 0, "episodes": 0}
                session = NeuralHCrabSession(
                    str(base), max_context_tokens=self.max_context_tokens
                )
                self._items[session_id] = session
            return session.engine.raw_vault.purge(user_id)

    def backend_name(self) -> str:
        """Backend label of the first live session (empty registry -> default)."""
        with self._lock:
            for session in self._items.values():
                return session.backend_name
        return "uninitialised"

    def close_all(self) -> None:
        with self._lock:
            for session in self._items.values():
                session.close()
            self._items.clear()


# --------------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------------- #
def create_app(
    sessions_dir: Optional[str] = None,
    *,
    max_context_tokens: int = 1500,
    max_sessions: int = 128,
) -> FastAPI:
    registry = SessionRegistry(
        Path(sessions_dir) if sessions_dir else DEFAULT_SESSIONS_DIR,
        max_context_tokens=max_context_tokens,
        max_sessions=max_sessions,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        registry.close_all()

    app = FastAPI(title="Neural H-CRAB local service", version="1.0.0", lifespan=lifespan)
    app.state.registry = registry

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            backend=registry.backend_name(),
            active_sessions=registry.count(),
            max_sessions=registry.max_sessions,
            default_max_context_tokens=registry.max_context_tokens,
            sessions_dir=str(registry.sessions_dir),
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(req: IngestRequest) -> IngestResponse:
        session_id = registry.validate(req.session_id)
        user_id = _validate_user_id(req.user_id)
        session = registry.get(session_id)
        turn = session.record_turn(
            req.user_message,
            req.assistant_reply,
            speaker=req.speaker or "user",
            valid_time=req.valid_time,
            user_id=user_id,
        )
        return IngestResponse(
            session_id=session_id,
            user=turn["user"],
            assistant=turn["assistant"],
            token_ledger=turn["token_ledger"],
            ledger=turn.get("ledger", {}) or {},
        )

    @app.post("/reset", response_model=ResetResponse)
    def reset(req: ResetRequest) -> ResetResponse:
        session_id = registry.validate(req.session_id)
        user_id = _validate_user_id(req.user_id)
        if user_id is not None:
            # Owner-scoped cleanup: purge only this owner's raw turns + episode
            # log from the live session, leaving other owners untouched.
            purged = registry.purge_user(session_id, user_id)
            return ResetResponse(
                session_id=session_id, reset=True, removed=False,
                purged=purged, user_id=user_id,
            )
        removed = registry.reset(session_id)
        return ResetResponse(session_id=session_id, reset=True, removed=removed)

    @app.post("/context", response_model=ContextResponse)
    def context(req: ContextRequest) -> ContextResponse:
        session_id = registry.validate(req.session_id)
        session = registry.get(session_id)
        prepared = session.prepare_prompt(req.user_message)
        return ContextResponse(
            session_id=session_id,
            system=prepared["system"],
            memory=prepared["memory"],
            user=prepared["user"],
            prompt=prepared["prompt"],
            context_tokens=prepared["context_tokens"],
            max_context_tokens=prepared["max_context_tokens"],
            token_ledger=prepared["token_ledger"],
            ledger=prepared.get("ledger", {}) or {},
            packet=prepared["packet"],
        )

    @app.post("/verify", response_model=VerifyResponse)
    def verify(req: VerifyRequest) -> VerifyResponse:
        session_id = registry.validate(req.session_id)
        session = registry.get(session_id)
        result = session.verify_reply(req.user_message, req.reply)
        return VerifyResponse(
            session_id=session_id,
            verification=result["verification"],
            guarded_reply=result["guarded_reply"],
            context_tokens=result["context_tokens"],
            max_context_tokens=result["max_context_tokens"],
            token_ledger=result["token_ledger"],
            ledger=result.get("ledger", {}) or {},
        )

    @app.get("/traces", response_model=TracesResponse)
    def traces(session_id: str, limit: int = 20) -> TracesResponse:
        sid = registry.validate(session_id)
        session = registry.get(sid)
        return TracesResponse(session_id=sid, traces=session.traces(limit=limit))

    @app.get("/raw", response_model=RawTurnsResponse)
    def raw(session_id: str, user_id: Optional[str] = None, limit: int = 100) -> RawTurnsResponse:
        """Read turns verbatim from the lossless raw vault (owner-scoped)."""
        sid = registry.validate(session_id)
        uid = _validate_user_id(user_id)
        session = registry.get(sid)
        turns = session.raw_turns(user_id=uid, limit=limit)
        return RawTurnsResponse(session_id=sid, user_id=uid, count=len(turns), turns=turns)

    return app


app = create_app()


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Neural H-CRAB local HTTP service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--sessions-dir", default=str(DEFAULT_SESSIONS_DIR))
    parser.add_argument("--max-context-tokens", type=int, default=1500)
    parser.add_argument("--max-sessions", type=int, default=128)
    args = parser.parse_args(argv)

    import uvicorn

    uvicorn.run(
        create_app(
            args.sessions_dir,
            max_context_tokens=args.max_context_tokens,
            max_sessions=args.max_sessions,
        ),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
