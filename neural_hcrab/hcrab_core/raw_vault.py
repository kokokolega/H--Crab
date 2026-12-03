"""Lossless raw vault + ``user_id`` ownership enforcement.

The derived graph (entities / propositions / hyperedges) is deliberately
*lossy*: it admits, repairs, merges and supersedes. The raw vault is the
opposite -- an append-only, content-addressed log that keeps **every** ingested
turn verbatim (user *and* assistant), so nothing is ever truly dropped and the
graph can always be re-derived.

Design:

* **Append-only.** Rows are only ever inserted; ``raw_id`` is derived from a
  content hash of ``(user_id, role, text)`` so a replayed turn is idempotent
  (``INSERT OR IGNORE`` never mutates or duplicates).
* **Ownership-enforced.** ``user_id`` is a first-class, validated column. It is
  written on every insert and is the scoping key for retrieval
  (:meth:`RawVault.fetch`) and cleanup (:meth:`RawVault.purge`), matching the
  episode log's ``user_id`` column so the two stay consistent.

:func:`normalize_user_id` is the single validation point: an empty id falls back
to ``"default"`` (single-tenant callers are unaffected) and a malformed id is
rejected, so a hostile owner key can never reach SQL as anything but a bound
parameter / filesystem-safe token.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Optional

from .schemas import stable_id

DEFAULT_USER_ID = "default"

#: Filesystem/URL-safe owner key. Starts alphanumeric; ``@`` and ``.``/``-``/``_``
#: are allowed (emails / UUIDs); bounded so a key cannot smuggle a path or a
#: multi-megabyte payload into an index.
_USER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,127}$")


def normalize_user_id(user_id: Optional[str], *, default: str = DEFAULT_USER_ID) -> str:
    """Validate + canonicalise an owner key (empty -> ``default``).

    Raises :class:`ValueError` on an id that is not filesystem-safe, so callers
    fail loudly at the boundary instead of persisting an unscopeable row.
    """
    uid = (user_id or "").strip() or default
    if not _USER_ID_RE.match(uid):
        raise ValueError(
            f"invalid user_id {user_id!r}: use [A-Za-z0-9_.@-], start alphanumeric, <= 128 chars"
        )
    return uid


def content_hash(*parts: Any) -> str:
    """Deterministic blake2b hash over the tuple that uniquely identifies a row."""
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        h.update(b"\x1f")
        h.update((p if p is not None else "").__str__().encode("utf-8"))
    return h.hexdigest()


class RawVault:
    """Append-only, user-scoped accessor over the ``raw_vault`` table."""

    def __init__(self, store: Any) -> None:
        self.store = store

    # ------------------------------------------------------------------ #
    def append(
        self,
        *,
        user_id: Optional[str],
        turn_id: str,
        role: str,
        speaker: str,
        text: str,
        valid_time: Optional[float] = None,
        tx: Optional[float] = None,
        session: str = "",
        meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Append one raw turn (idempotent). Returns the stable ``raw_id``.

        Nothing is filtered, repaired or dropped here -- the vault keeps the
        turn even when the graph rejects every proposition it contained.
        """
        uid = normalize_user_id(user_id)
        body = text or ""
        chash = content_hash(uid, role, body)
        raw_id = stable_id("raw", turn_id, role, chash)
        with self.store.conn:
            self.store.conn.execute(
                "INSERT OR IGNORE INTO raw_vault(raw_id, user_id, session, turn_id, role, speaker, "
                "valid_time, tx, content_hash, text, meta) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (raw_id, uid, session or "", turn_id or "", role or "user", speaker or "",
                 valid_time, tx, chash, body, json.dumps(meta or {})),
            )
        return raw_id

    # ------------------------------------------------------------------ #
    def fetch(
        self,
        *,
        user_id: Optional[str] = None,
        turn_ids: Optional[Iterable[str]] = None,
        session: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Read raw turns, newest-last (chronological), optionally owner-scoped.

        ``user_id`` is normalised before use so an empty owner reads ``default``
        rather than silently matching every row.
        """
        clauses: List[str] = []
        params: List[Any] = []
        if user_id is not None:
            clauses.append("user_id=?")
            params.append(normalize_user_id(user_id))
        if session is not None:
            clauses.append("session=?")
            params.append(session)
        ids = [t for t in (turn_ids or []) if t]
        if ids:
            clauses.append("turn_id IN (%s)" % ",".join("?" * len(ids)))
            params.extend(ids)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        query = f"SELECT * FROM raw_vault{where} ORDER BY tx ASC, rowid ASC"
        if limit:
            query += " LIMIT ?"
            params.append(int(limit))
        out: List[Dict[str, Any]] = []
        for r in self.store.conn.execute(query, params):
            out.append({
                "raw_id": r["raw_id"], "user_id": r["user_id"], "session": r["session"],
                "turn_id": r["turn_id"], "role": r["role"], "speaker": r["speaker"],
                "valid_time": r["valid_time"], "tx": r["tx"],
                "content_hash": r["content_hash"], "text": r["text"],
                "meta": json.loads(r["meta"]) if r["meta"] else {},
            })
        return out

    # ------------------------------------------------------------------ #
    def purge(self, user_id: str) -> Dict[str, int]:
        """Delete one owner's raw turns *and* episode rows (cleanup path)."""
        return self.store.purge_user(normalize_user_id(user_id))

    def count(self, user_id: Optional[str] = None) -> int:
        if user_id is None:
            row = self.store.conn.execute("SELECT COUNT(*) c FROM raw_vault").fetchone()
        else:
            row = self.store.conn.execute(
                "SELECT COUNT(*) c FROM raw_vault WHERE user_id=?", (normalize_user_id(user_id),)
            ).fetchone()
        return int(row["c"])

    def stats(self) -> Dict[str, Any]:
        rows = self.store.conn.execute(
            "SELECT user_id, COUNT(*) c FROM raw_vault GROUP BY user_id ORDER BY c DESC"
        ).fetchall()
        total = self.store.conn.execute("SELECT COUNT(*) c FROM raw_vault").fetchone()["c"]
        return {"total": int(total), "by_user": {r["user_id"]: int(r["c"]) for r in rows}}


__all__ = ["RawVault", "normalize_user_id", "content_hash", "DEFAULT_USER_ID"]
