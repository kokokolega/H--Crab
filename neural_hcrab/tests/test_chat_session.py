"""Tests for :class:`NeuralHCrabSession` and the local FastAPI service.

Coverage
--------
* multi-turn belief updates (ACTIVE vs SUPERSEDED) survive across turns
* assistant-hallucination isolation: ``role="assistant"`` never mutates belief state
* per-session SQLite isolation
* zero-token invariant (``token_ledger == 0``) + context budget (``tokens <= 1500``)
* context-manager / close safety and durability across reopen
* the ``/ingest``, ``/context`` and ``/health`` HTTP endpoints (incl. session id
  validation)

Every test runs against its own throw-away SQLite database, so the suite is
order-independent and never touches real workspace state.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neural_hcrab.hcrab_core.chat_session import NeuralHCrabSession  # noqa: E402
from neural_hcrab.hcrab_core.perception import normalize_text  # noqa: E402


@pytest.fixture()
def db_path(tmp_path: Path) -> str:
    return str(tmp_path / "session.db")


# --------------------------------------------------------------------------- #
# Session wrapper
# --------------------------------------------------------------------------- #
def test_multi_turn_state_updates(db_path: str) -> None:
    with NeuralHCrabSession(db_path) as session:
        session.record_turn("Alice lives in Paris.", "Noted.")
        first = session.engine.aggregate(subject="Alice")
        assert first["total"] == 1
        assert "Paris" in first["groups"]

        # A later turn supersedes the old belief.
        session.record_turn("Alice lives in Berlin.", "Updated.")
        after = session.engine.aggregate(subject="Alice")
        assert after["total"] == 1
        assert "Berlin" in after["groups"]
        assert "Paris" not in after["groups"]

        # ... and the compiled context reflects the *current* ACTIVE value.
        prepared = session.prepare_prompt("Where does Alice live?")
        zone_a = prepared["packet"]["zone_a_identity"]
        assert "Berlin" in zone_a
        assert "state=ACTIVE" in zone_a

        assert session.token_ledger == 0


def test_assistant_reply_never_overwrites_user_facts(db_path: str) -> None:
    with NeuralHCrabSession(db_path) as session:
        turn = session.record_turn("Alice lives in Paris.", "Alice lives in Tokyo.")
        # The read-only path must be visible on the assistant turn result, and it
        # must produce no propositions / edges of its own.
        assert turn["assistant"] is not None
        assert any("read-only" in n for n in turn["assistant"]["notes"])
        assert turn["assistant"]["propositions"] == []
        assert turn["assistant"]["edges"] == []
        assert turn["token_ledger"] == 0

        agg = session.engine.aggregate(subject="Alice")
        assert agg["total"] == 1
        assert "Paris" in agg["groups"]
        assert "Tokyo" not in agg["groups"]

        # A hallucinated *new* fact from the assistant must not enter memory either.
        turn2 = session.record_turn("Hello!", "Bob is a doctor.")
        assert turn2["assistant"]["propositions"] == []
        bob = session.engine.store.conn.execute(
            "SELECT 1 FROM entities WHERE surface_norm=?", (normalize_text("Bob"),)
        ).fetchone()
        assert bob is None


def test_session_isolation(tmp_path: Path) -> None:
    db_a = str(tmp_path / "a.db")
    db_b = str(tmp_path / "b.db")
    with NeuralHCrabSession(db_a) as a, NeuralHCrabSession(db_b) as b:
        a.record_turn("Alice lives in Paris.", "ok")
        assert a.engine.aggregate(subject="Alice")["total"] == 1
        # session B shares no belief state
        assert b.engine.aggregate(subject="Alice")["total"] == 0
        assert a.db_path != b.db_path

    assert Path(db_a).exists() and Path(db_b).exists()

    # reopening A restores its own isolated state
    with NeuralHCrabSession(db_a) as a2:
        assert a2.engine.aggregate(subject="Alice")["total"] == 1


def test_zero_token_and_context_budget(db_path: str) -> None:
    with NeuralHCrabSession(db_path) as session:
        for text in (
            "Alice lives in Paris.",
            "Bob works at Acme.",
            "Alice lives in Berlin.",
            "Acme is in Frankfurt.",
        ):
            session.record_turn(text, "ack")
        prepared = session.prepare_prompt("Tell me about Alice and Acme")
        assert prepared["token_ledger"] == 0
        assert prepared["context_tokens"] <= 1500
        assert prepared["context_tokens"] == prepared["packet"]["token_estimate"]
        assert session.token_ledger == 0
        assert session.stats()["token_ledger"] == 0
        assert "SUPERSEDED" in prepared["system"]


def test_small_context_budget_is_respected(tmp_path: Path) -> None:
    db = str(tmp_path / "small.db")
    with NeuralHCrabSession(db, max_context_tokens=200) as session:
        for text in ("Alice lives in Paris.", "Bob works at Acme.", "Carol likes oranges."):
            session.record_turn(text, "ack")
        prepared = session.prepare_prompt("Where does Alice live?")
        assert prepared["context_tokens"] <= 200
        assert prepared["max_context_tokens"] == 200


def test_grounding_prompt_flags_disputes(db_path: str) -> None:
    with NeuralHCrabSession(db_path) as session:
        t = 1000.0
        session.engine.ingest_turn("Carol likes apples.", speaker="user", role="user", valid_time=t)
        session.engine.ingest_turn("Carol likes oranges.", speaker="user", role="user", valid_time=t)
        prepared = session.prepare_prompt("What does Carol like?")
        assert "- dispute:" in prepared["memory"]
        assert prepared["token_ledger"] == 0


def test_context_manager_close_is_safe_and_durable(db_path: str) -> None:
    session = NeuralHCrabSession(db_path)
    session.record_turn("Alice lives in Paris.", "ok")
    session.close()
    session.close()  # idempotent

    with NeuralHCrabSession(db_path) as reopened:
        assert reopened.engine.aggregate(subject="Alice")["total"] == 1


def test_system_prompt_encodes_grounding_rules() -> None:
    from neural_hcrab.hcrab_core.chat_session import SYSTEM_PROMPT

    for token in ("ACTIVE", "SUPERSEDED", "DISPUTED", "functional", "sum"):
        assert token in SYSTEM_PROMPT


# --------------------------------------------------------------------------- #
# HTTP service
# --------------------------------------------------------------------------- #
@pytest.fixture()
def client(tmp_path: Path):
    from fastapi.testclient import TestClient

    from neural_hcrab.api_server import create_app

    app = create_app(str(tmp_path / "sessions"))
    with TestClient(app) as test_client:
        yield test_client


def test_http_health(client) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["sessions_dir"].endswith("sessions")


def test_http_ingest_context_and_isolation(client) -> None:
    r = client.post(
        "/ingest",
        json={"session_id": "u1", "user_message": "Alice lives in Paris.", "assistant_reply": "ok"},
    )
    assert r.status_code == 200
    assert r.json()["token_ledger"] == 0

    ctx = client.post("/context", json={"session_id": "u1", "user_message": "Where does Alice live?"})
    assert ctx.status_code == 200
    body = ctx.json()
    assert "Paris" in body["memory"]
    assert body["token_ledger"] == 0
    assert body["context_tokens"] <= 1500

    # a different session_id sees an empty memory
    other = client.post(
        "/context", json={"session_id": "u2", "user_message": "Where does Alice live?"}
    ).json()
    assert "Paris" not in other["memory"]


def test_http_rejects_unsafe_session_id(client) -> None:
    r = client.post("/context", json={"session_id": "../evil", "user_message": "hi"})
    assert r.status_code == 400
