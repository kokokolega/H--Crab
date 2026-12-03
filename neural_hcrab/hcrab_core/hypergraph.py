"""Bitemporal hypergraph storage for Neural H-CRAB.

* **SQLite in WAL mode** on SSD -- durable, concurrent-reader friendly, zero
  external services.
* **Byte-Budgeted Sparse LRU** -- a 2Q-style (probation/protected) cache whose
  eviction is driven by a *byte budget* (default 1 GB) rather than entry count.
* **NLI state machine** -- a trainable/thresholded natural-language-inference
  controller that turns incoming propositions into bitemporal state transitions
  (entail / contradict / supersede / retract) without any lexicon.
* **Entity resolver** -- surfaces are canonicalised with an embedding + surface
  similarity scorer; exact matches use Unicode NFKC+casefold (never a word list).

Two orthogonal time axes are stored per row:

* ``valid_from`` / ``valid_to``  -- when the fact holds *in the world*.
* ``tx_from``    / ``tx_to``     -- when the fact was believed *by the engine*.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from ..config.settings import Settings
from .perception import (
    EntityMergeScorer,
    bytes_to_vec,
    char_ngrams,
    cosine,
    jaccard,
    l2_normalize,
    mean_vec,
    normalize_text,
    vec_to_bytes,
)
from .schemas import EntitySpan, Hyperedge, Proposition, stable_id

# --------------------------------------------------------------------------- #
# Byte-budgeted sparse LRU cache
# --------------------------------------------------------------------------- #
class ByteBudgetedLRUCache:
    """A 2Q-style LRU whose capacity is expressed in **bytes**.

    New items enter a *probation* segment (sparse admission). Items touched at
    least ``min_promote_hits`` times are promoted to the *protected* segment.
    Eviction drains probation first, so rarely-reused bulk data never displaces
    hot working-set entries.
    """

    def __init__(self, max_bytes: int, probation_fraction: float = 0.25,
                 min_promote_hits: int = 2) -> None:
        self.max_bytes = max(1, int(max_bytes))
        self.probation_bytes = int(self.max_bytes * max(0.0, min(1.0, probation_fraction)))
        self.protected_bytes = self.max_bytes - self.probation_bytes
        self.min_promote_hits = max(1, int(min_promote_hits))
        self._probation: "OrderedDict[Any, Tuple[Any, int]]" = OrderedDict()
        self._protected: "OrderedDict[Any, Tuple[Any, int]]" = OrderedDict()
        self._hits: Dict[Any, int] = {}
        self._lock = threading.RLock()
        self.stats = {"hits": 0, "misses": 0, "evictions": 0, "insertions": 0, "promotions": 0}

    # -- accounting ------------------------------------------------------- #
    @property
    def probation_size(self) -> int:
        return sum(n for _, n in self._probation.values())

    @property
    def protected_size(self) -> int:
        return sum(n for _, n in self._protected.values())

    @property
    def bytes(self) -> int:
        return self.probation_size + self.protected_size

    def __len__(self) -> int:
        return len(self._probation) + len(self._protected)

    # -- api -------------------------------------------------------------- #
    def get(self, key: Any) -> Any:
        with self._lock:
            if key in self._protected:
                val, n = self._protected.pop(key)
                self._protected[key] = (val, n)
                self.stats["hits"] += 1
                return val
            if key in self._probation:
                val, n = self._probation.pop(key)
                self._hits[key] = self._hits.get(key, 1) + 1
                if self._hits[key] >= self.min_promote_hits:
                    self._protected[key] = (val, n)
                    self._hits.pop(key, None)
                    self.stats["promotions"] += 1
                    self._enforce_budget()
                else:
                    self._probation[key] = (val, n)
                self.stats["hits"] += 1
                return val
            self.stats["misses"] += 1
            return None

    def put(self, key: Any, value: Any, nbytes: Optional[int] = None) -> None:
        n = int(nbytes) if nbytes is not None else _estimate_bytes(value)
        if n > self.max_bytes:
            return  # cannot ever fit; never poison the cache
        with self._lock:
            if key in self._protected or key in self._probation:
                self._probation.pop(key, None)
                self._protected.pop(key, None)
            elif n <= self.probation_bytes:
                self.stats["insertions"] += 1
            # Oversized-but-fittable entries skip probation so they are not
            # immediately re-evicted by the probation segment cap.
            if n > self.probation_bytes:
                self._protected[key] = (value, n)
            else:
                self._probation[key] = (value, n)
            self._enforce_budget()

    def invalidate(self, key: Any) -> None:
        with self._lock:
            self._probation.pop(key, None)
            self._protected.pop(key, None)
            self._hits.pop(key, None)

    def _enforce_budget(self) -> None:
        while self.probation_size > self.probation_bytes and len(self._probation) > 1:
            k, _ = self._probation.popitem(last=False)
            self._hits.pop(k, None)
            self.stats["evictions"] += 1
        while self.bytes > self.max_bytes:
            if len(self._probation) > 1:
                k, _ = self._probation.popitem(last=False)
                self._hits.pop(k, None)
            elif self._protected or self._probation:
                if self._probation:
                    k, _ = self._probation.popitem(last=False)
                    self._hits.pop(k, None)
                else:
                    k, _ = self._protected.popitem(last=False)
            else:
                break
            self.stats["evictions"] += 1

    def clear(self) -> None:
        with self._lock:
            self._probation.clear()
            self._protected.clear()
            self._hits.clear()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "max_bytes": self.max_bytes,
                "bytes": self.bytes,
                "entries": len(self),
                "probation_entries": len(self._probation),
                "protected_entries": len(self._protected),
                **self.stats,
            }


def _estimate_bytes(value: Any) -> int:
    if value is None:
        return 64
    if isinstance(value, (bytes, bytearray)):
        return len(value) + 64
    if isinstance(value, str):
        return len(value.encode("utf-8")) + 64
    if isinstance(value, Proposition):
        return 512
    if isinstance(value, Hyperedge):
        return 512
    return 256


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
SCHEMA: str = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS entities(
    entity_id    TEXT PRIMARY KEY,
    surface      TEXT NOT NULL,
    surface_norm TEXT NOT NULL,
    entity_type  TEXT,
    embedding    BLOB,
    salience     REAL DEFAULT 0.0,
    mentions     INTEGER DEFAULT 0,
    first_tx     REAL,
    last_tx      REAL
);
CREATE INDEX IF NOT EXISTS idx_entities_norm ON entities(surface_norm);

CREATE TABLE IF NOT EXISTS entity_alias(
    alias_norm   TEXT NOT NULL,
    entity_id    TEXT NOT NULL,
    PRIMARY KEY(alias_norm, entity_id)
);

CREATE TABLE IF NOT EXISTS predicates(
    predicate_id TEXT PRIMARY KEY,
    surface      TEXT,
    surface_norm TEXT,
    centroid     BLOB,
    count        INTEGER DEFAULT 0,
    functional   INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS propositions(
    prop_id          TEXT PRIMARY KEY,
    subject_id       TEXT,
    predicate_id     TEXT,
    predicate_surface TEXT,
    object_id        TEXT,
    object_literal   TEXT,
    polarity         REAL DEFAULT 1.0,
    modal            TEXT,
    act              TEXT,
    confidence       REAL DEFAULT 0.5,
    valid_from       REAL,
    valid_to         REAL,
    tx_from          REAL,
    tx_to            REAL,
    nli_state        TEXT,
    source_turn      TEXT,
    speaker          TEXT,
    embedding        BLOB,
    meta             TEXT,
    safety_pinned    INTEGER DEFAULT 0,
    needs_reextraction INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_props_sp ON propositions(subject_id, predicate_id);
CREATE INDEX IF NOT EXISTS idx_props_tx ON propositions(tx_to);
CREATE INDEX IF NOT EXISTS idx_props_valid ON propositions(valid_from, valid_to);
CREATE INDEX IF NOT EXISTS idx_props_pred ON propositions(predicate_id);
CREATE INDEX IF NOT EXISTS idx_props_safety ON propositions(safety_pinned);

CREATE TABLE IF NOT EXISTS hyperedges(
    edge_id    TEXT PRIMARY KEY,
    kind       TEXT,
    label      TEXT,
    weight     REAL DEFAULT 1.0,
    valid_from REAL, valid_to REAL,
    tx_from    REAL, tx_to REAL,
    nli_state  TEXT,
    meta       TEXT
);
CREATE INDEX IF NOT EXISTS idx_edges_kind ON hyperedges(kind);
CREATE INDEX IF NOT EXISTS idx_edges_tx ON hyperedges(tx_to);

CREATE TABLE IF NOT EXISTS hyperedge_members(
    edge_id   TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    role      TEXT
);
CREATE INDEX IF NOT EXISTS idx_members_entity ON hyperedge_members(entity_id);

CREATE TABLE IF NOT EXISTS hyperedge_props(edge_id TEXT NOT NULL, prop_id TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_hprops_prop ON hyperedge_props(prop_id);

CREATE TABLE IF NOT EXISTS conflicts(
    conflict_id TEXT PRIMARY KEY,
    prop_a      TEXT,
    prop_b      TEXT,
    verdict     TEXT,
    score       REAL,
    detail      TEXT,
    ts          REAL
);
CREATE INDEX IF NOT EXISTS idx_conflicts_ts ON conflicts(ts);

CREATE TABLE IF NOT EXISTS constraints(
    constraint_id TEXT PRIMARY KEY,
    predicate_id  TEXT,
    kind          TEXT,
    value         TEXT,
    source_turn   TEXT,
    ts            REAL
);

CREATE TABLE IF NOT EXISTS episodes(
    turn_id    TEXT PRIMARY KEY,
    tx         REAL,
    valid_time REAL,
    speaker    TEXT,
    act        TEXT,
    text       TEXT,
    entities   TEXT,
    props      TEXT,
    user_id    TEXT DEFAULT 'default'
);
CREATE INDEX IF NOT EXISTS idx_episodes_tx ON episodes(tx);
CREATE INDEX IF NOT EXISTS idx_episodes_user ON episodes(user_id);

CREATE TABLE IF NOT EXISTS episode_vectors(
    turn_id TEXT PRIMARY KEY,
    dim     INTEGER,
    vec     BLOB
);

-- Lossless raw vault: an append-only, content-addressed log of every ingested
-- turn (user *and* assistant/system), independent of the lossy derived graph.
-- Rows are never mutated in place; ``raw_id`` is a content hash so a replayed
-- turn is idempotent (``INSERT OR IGNORE``). ``user_id`` is the ownership key
-- enforced across storage, retrieval and cleanup.
CREATE TABLE IF NOT EXISTS raw_vault(
    raw_id       TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL DEFAULT 'default',
    session      TEXT DEFAULT '',
    turn_id      TEXT DEFAULT '',
    role         TEXT DEFAULT 'user',
    speaker      TEXT DEFAULT '',
    valid_time   REAL,
    tx           REAL,
    content_hash TEXT,
    text         TEXT,
    meta         TEXT
);
CREATE INDEX IF NOT EXISTS idx_raw_user ON raw_vault(user_id);
CREATE INDEX IF NOT EXISTS idx_raw_turn ON raw_vault(turn_id);
CREATE INDEX IF NOT EXISTS idx_raw_hash ON raw_vault(content_hash);

CREATE TABLE IF NOT EXISTS doc_freq(term TEXT PRIMARY KEY, df INTEGER);

CREATE TABLE IF NOT EXISTS request_traces(
    trace_id   TEXT PRIMARY KEY,
    ts         REAL,
    kind       TEXT,
    session    TEXT,
    payload    TEXT
);
CREATE INDEX IF NOT EXISTS idx_traces_ts ON request_traces(ts);
"""


# --------------------------------------------------------------------------- #
# NLI state machine
# --------------------------------------------------------------------------- #
@dataclass
class Verdict:
    verdict: str          # ENTAIL | CONTRADICT | SUPERSEDE | RETRACT | NEUTRAL
    existing: Proposition
    score: float
    detail: str = ""


class NLIStateMachine:
    """Maps (new proposition, existing beliefs) -> bitemporal transitions.

    The thresholds are *learned / tunable* parameters (see ``scripts/train_heads.py``);
    no lexical rule (no negation word list, no antonym table) is used anywhere.
    """

    def __init__(self, settings: Settings) -> None:
        self.contradiction_thr = settings.nli_contradiction_threshold
        self.entailment_thr = settings.nli_entailment_threshold

    def same_object(self, a: Proposition, b: Proposition) -> bool:
        if a.object_id and b.object_id:
            return a.object_id == b.object_id
        la = normalize_text(a.object_literal or "")
        lb = normalize_text(b.object_literal or "")
        if la or lb:
            return la == lb
        return False

    def object_similarity(self, a: Proposition, b: Proposition, emb_a: Sequence[float] = (),
                          emb_b: Sequence[float] = ()) -> float:
        if self.same_object(a, b):
            return 1.0
        if emb_a and emb_b:
            return max(0.0, cosine(emb_a, emb_b))
        return 0.0

    def evaluate(self, new_prop: Proposition, existing: Sequence[Proposition],
                 new_obj_emb: Sequence[float] = (), functional: bool = False) -> List[Verdict]:
        verdicts: List[Verdict] = []
        act = new_prop.act
        for e in existing:
            if e.prop_id == new_prop.prop_id:
                continue
            if e.subject_id != new_prop.subject_id or e.predicate_id != new_prop.predicate_id:
                continue
            same_obj = self.same_object(new_prop, e)
            pol_flip = (new_prop.polarity >= 0) != (e.polarity >= 0)

            if act == "RETRACT":
                verdicts.append(Verdict("RETRACT", e, 0.95, "source withdrew belief"))
                continue
            if act == "CONFIRM":
                if same_obj and not pol_flip:
                    verdicts.append(Verdict("ENTAIL", e, 0.97, "explicit confirmation"))
                    continue
                # A "confirmation" that re-states a *different* value (or flips
                # polarity) is not really a confirmation of this belief -- route
                # it through the normal supersede / contradict logic below.
            if act == "HYPOTHESIZE":
                verdicts.append(Verdict("NEUTRAL", e, 0.5, "hypothetical, no commitment"))
                continue

            if same_obj:
                if pol_flip:
                    verdicts.append(Verdict("CONTRADICT", e, 0.9, "polarity conflict"))
                else:
                    score = 0.85 if act in ("ASSERT", "CONFIRM") else 0.6
                    if score >= self.entailment_thr - 0.15:
                        verdicts.append(Verdict("ENTAIL", e, score, "same assertion repeated"))
                continue

            # different object
            sim = self.object_similarity(new_prop, e)
            if functional:
                verdicts.append(Verdict("CONTRADICT", e, max(0.8, sim), "functional relation conflict"))
                continue
            if act == "CORRECT":
                verdicts.append(Verdict("SUPERSEDE", e, 0.92, "explicit correction"))
                continue
            if new_prop.valid_from > e.valid_from:
                verdicts.append(Verdict("SUPERSEDE", e, 0.8, "newer valid-time interval"))
            elif new_prop.valid_from < e.valid_from:
                verdicts.append(Verdict("NEUTRAL", e, 0.5, "older interval, kept as history"))
            else:
                verdicts.append(Verdict("CONTRADICT", e, 0.75, "simultaneous divergent values"))
        return verdicts


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #
class BitemporalHypergraph:
    """SQLite-backed bitemporal hypergraph with a byte-budgeted entity cache."""

    ENTITY_INDEX_CAP = 8192

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.ensure_dirs()
        self.conn = sqlite3.connect(settings.db_path, timeout=30.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._configure(settings)
        with self.conn:
            self.conn.executescript(SCHEMA)
            self._migrate()
        self.cache = ByteBudgetedLRUCache(
            max_bytes=settings.cache_max_mb * 1024 * 1024,
            probation_fraction=settings.cache_probation_fraction,
            min_promote_hits=settings.cache_min_promote_hits,
        )
        self._predicates: Dict[str, Dict[str, Any]] = {}
        self._entity_index: "OrderedDict[str, List[float]]" = OrderedDict()
        self._load_predicates()
        self._load_entity_index()
        self._df_terms = self._load_df_terms()

    def _migrate(self) -> None:
        """Idempotently add columns introduced after the first schema revision.

        ``CREATE TABLE IF NOT EXISTS`` never alters an existing table, so a
        database written by an older engine must be upgraded in place. Guarded
        by ``PRAGMA table_info`` so re-running is a no-op.
        """
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(propositions)")}
        if "safety_pinned" not in cols:
            self.conn.execute("ALTER TABLE propositions ADD COLUMN safety_pinned INTEGER DEFAULT 0")
        if "needs_reextraction" not in cols:
            self.conn.execute("ALTER TABLE propositions ADD COLUMN needs_reextraction INTEGER DEFAULT 0")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_props_safety ON propositions(safety_pinned)")
        # ``user_id`` ownership column on the episode log (added after the first
        # schema revision). ``CREATE TABLE IF NOT EXISTS`` never alters an
        # existing table, so an older DB is upgraded in place; existing rows
        # backfill to the default owner.
        ep_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(episodes)")}
        if "user_id" not in ep_cols:
            self.conn.execute("ALTER TABLE episodes ADD COLUMN user_id TEXT DEFAULT 'default'")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_user ON episodes(user_id)")

    # -- connection -------------------------------------------------------- #
    def _configure(self, s: Settings) -> None:
        cur = self.conn.cursor()
        cur.execute(f"PRAGMA journal_mode={s.sqlite_journal_mode}")
        cur.execute(f"PRAGMA synchronous={s.sqlite_synchronous}")
        cur.execute(f"PRAGMA busy_timeout={int(s.sqlite_busy_timeout_ms)}")
        cur.execute(f"PRAGMA cache_size={int(s.sqlite_cache_kib)}")
        cur.execute(f"PRAGMA mmap_size={int(s.sqlite_mmap_bytes)}")
        cur.execute(f"PRAGMA temp_store={s.sqlite_temp_store}")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA wal_autocheckpoint=1000")
        self.journal_mode = cur.execute("PRAGMA journal_mode").fetchone()[0]

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    # -- meta -------------------------------------------------------------- #
    def set_meta(self, key: str, value: Any) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value)),
            )

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def stats(self) -> Dict[str, Any]:
        cur = self.conn.cursor()
        def count(t: str, where: str = "") -> int:
            return cur.execute(f"SELECT COUNT(*) c FROM {t} {where}").fetchone()["c"]
        return {
            "db_path": self.settings.db_path,
            "journal_mode": self.journal_mode,
            "entities": count("entities"),
            "predicates": count("predicates"),
            "propositions": count("propositions"),
            "active_propositions": count("propositions", "WHERE tx_to IS NULL AND nli_state IN ('ACTIVE','CONFIRMED','DISPUTED')"),
            "hyperedges": count("hyperedges"),
            "conflicts": count("conflicts"),
            "constraints": count("constraints"),
            "episodes": count("episodes"),
            "cache": self.cache.snapshot(),
        }

    # -- document frequency (language-agnostic IDF) ------------------------ #
    def _load_df_terms(self) -> Dict[str, int]:
        return {r["term"]: r["df"] for r in self.conn.execute("SELECT term, df FROM doc_freq")}

    def bump_df(self, terms: Iterable[str]) -> None:
        terms = set(terms)
        if not terms:
            return
        with self.conn:
            for t in terms:
                self.conn.execute(
                    "INSERT INTO doc_freq(term, df) VALUES(?,1) ON CONFLICT(term) DO UPDATE SET df=df+1", (t,)
                )
        for t in terms:
            self._df_terms[t] = self._df_terms.get(t, 0) + 1

    def df_lookup(self, term: str) -> int:
        return self._df_terms.get(term, 0)

    def doc_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) c FROM episodes").fetchone()["c"]

    # -- entities ---------------------------------------------------------- #
    def _load_entity_index(self) -> None:
        rows = self.conn.execute(
            "SELECT entity_id, embedding FROM entities ORDER BY last_tx DESC LIMIT ?", (self.ENTITY_INDEX_CAP,)
        ).fetchall()
        for r in rows:
            if r["embedding"]:
                self._entity_index[r["entity_id"]] = bytes_to_vec(r["embedding"])

    def _index_entity(self, entity_id: str, emb: Sequence[float]) -> None:
        if not emb:
            return
        self._entity_index[entity_id] = list(emb)
        self._entity_index.move_to_end(entity_id)
        while len(self._entity_index) > self.ENTITY_INDEX_CAP:
            self._entity_index.popitem(last=False)

    def get_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        cached = self.cache.get(("entity", entity_id))
        if cached is not None:
            return cached
        row = self.conn.execute("SELECT * FROM entities WHERE entity_id=?", (entity_id,)).fetchone()
        if not row:
            return None
        rec = {
            "entity_id": row["entity_id"],
            "surface": row["surface"],
            "entity_type": row["entity_type"],
            "embedding": bytes_to_vec(row["embedding"]) if row["embedding"] else [],
            "salience": row["salience"],
            "mentions": row["mentions"],
        }
        self.cache.put(("entity", entity_id), rec)
        return rec

    def resolve_entity(self, span: EntitySpan, scorer: EntityMergeScorer, tx: float) -> str:
        """Canonicalise a mention to a stable entity id."""
        s = self.settings
        norm = normalize_text(span.surface)
        emb = span.embedding or []

        candidates: List[Tuple[str, List[float], str]] = []
        rows = self.conn.execute(
            "SELECT e.entity_id, e.embedding, e.entity_type FROM entity_alias a "
            "JOIN entities e ON e.entity_id=a.entity_id WHERE a.alias_norm=?",
            (norm,),
        ).fetchall()
        for r in rows:
            candidates.append((r["entity_id"], bytes_to_vec(r["embedding"]) if r["embedding"] else [], r["entity_type"]))

        if not candidates and emb:
            scored = [
                (cosine(emb, e), eid) for eid, e in self._entity_index.items() if e
            ]
            scored.sort(reverse=True)
            for cos, eid in scored[:5]:
                if cos < s.entity_merge_threshold - 0.05:
                    break
                rec = self.conn.execute(
                    "SELECT embedding, entity_type FROM entities WHERE entity_id=?", (eid,)
                ).fetchone()
                if rec:
                    candidates.append((eid, bytes_to_vec(rec["embedding"]) if rec["embedding"] else [], rec["entity_type"]))

        best_id, best_score = "", 0.0
        for eid, e_emb, e_type in candidates:
            e_surface_norm = self.conn.execute(
                "SELECT surface_norm FROM entities WHERE entity_id=?", (eid,)
            ).fetchone()
            e_norm = e_surface_norm["surface_norm"] if e_surface_norm else ""
            cos = cosine(emb, e_emb) if (emb and e_emb) else 0.0
            exact = e_norm == norm
            jac = jaccard(char_ngrams(norm, 3), char_ngrams(e_norm, 3))
            feats = scorer.features(cos, exact, jac, e_type == span.entity_type,
                                    _len_ratio(norm, e_norm), _script_signature(norm) == _script_signature(e_norm))
            sc = scorer.score(feats)
            if sc > best_score:
                best_id, best_score = eid, sc

        if best_id and best_score >= s.entity_merge_threshold:
            with self.conn:
                self.conn.execute(
                    "UPDATE entities SET mentions=mentions+1, last_tx=?, salience=MAX(salience,?) WHERE entity_id=?",
                    (tx, span.salience, best_id),
                )
                self.conn.execute(
                    "INSERT OR IGNORE INTO entity_alias(alias_norm, entity_id) VALUES(?,?)", (norm, best_id)
                )
            self.cache.invalidate(("entity", best_id))
            self._index_entity(best_id, emb)
            return best_id

        entity_id = stable_id("ent", norm)
        with self.conn:
            self.conn.execute(
                "INSERT INTO entities(entity_id, surface, surface_norm, entity_type, embedding, salience, mentions, first_tx, last_tx) "
                "VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(entity_id) DO UPDATE SET "
                "mentions=mentions+1, last_tx=excluded.last_tx, salience=MAX(entities.salience, excluded.salience)",
                (entity_id, span.surface, norm, span.entity_type, vec_to_bytes(emb), span.salience, 1, tx, tx),
            )
            self.conn.execute(
                "INSERT OR IGNORE INTO entity_alias(alias_norm, entity_id) VALUES(?,?)", (norm, entity_id)
            )
        self._index_entity(entity_id, emb)
        return entity_id

    # -- predicates -------------------------------------------------------- #
    def _load_predicates(self) -> None:
        for r in self.conn.execute("SELECT * FROM predicates"):
            self._predicates[r["predicate_id"]] = {
                "surface": r["surface"],
                "centroid": bytes_to_vec(r["centroid"]) if r["centroid"] else [],
                "count": r["count"],
                "functional": bool(r["functional"]),
            }

    def _surface_content_differs(self, a: str, b: str) -> bool:
        """True when two predicate surfaces differ by a *content-bearing* token.

        Content-bearing is decided purely from the corpus document frequency
        statistic: a surface token is content-bearing when it is rare
        (``df <= predicate_content_df_max``). Recurring framing tokens are
        ignored, so genuine synonym frames may still fuse while distinct
        relations (*"team server cost"* vs *"team travel cost"*) do not.
        Language-agnostic -- no stop-word / antonym list is consulted.
        """
        ta = {normalize_text(w) for w in a.split() if w}
        tb = {normalize_text(w) for w in b.split() if w}
        sym = ta ^ tb
        if not sym:
            return False
        max_df = int(self.settings.predicate_content_df_max)
        for tok in sym:
            if len(tok) < 2:
                continue
            if self.df_lookup(tok) <= max_df:
                return True
        return False

    def resolve_predicate(self, surface: str, embedding: Sequence[float]) -> str:
        s = self.settings
        norm = normalize_text(surface)
        # exact-surface hit (cheap, deterministic)
        for pid, rec in self._predicates.items():
            if rec["surface"] and normalize_text(str(rec["surface"])) == norm:
                self._update_predicate(pid, embedding, exact=True)
                return pid
        # embedding similarity hit
        best_id, best_cos = "", 0.0
        if embedding and any(embedding):
            for pid, rec in self._predicates.items():
                cent = rec["centroid"]
                if not cent:
                    continue
                # Never fuse two *non-empty* surfaces that differ by a
                # content-bearing token: "team server cost" and "team travel
                # cost" share a frame but are different relations. Decided from
                # corpus document frequency only -- no word list.
                if rec["surface"] and surface and self._surface_content_differs(str(rec["surface"]), surface):
                    continue
                c = cosine(embedding, cent)
                if c > best_cos:
                    best_id, best_cos = pid, c
        if best_id and best_cos >= s.predicate_merge_threshold:
            self._update_predicate(best_id, embedding)
            return best_id
        pid = stable_id("pred", norm)
        with self.conn:
            self.conn.execute(
                "INSERT INTO predicates(predicate_id, surface, surface_norm, centroid, count, functional) "
                "VALUES(?,?,?,?,?,?) ON CONFLICT(predicate_id) DO UPDATE SET count=predicates.count+1",
                (pid, surface, norm, vec_to_bytes(embedding), 1, 1 if s.default_relation_functional else 0),
            )
        self._predicates.setdefault(
            pid, {"surface": surface, "centroid": list(embedding), "count": 1,
                  "functional": s.default_relation_functional}
        )
        return pid

    def _update_predicate(self, pid: str, embedding: Sequence[float], exact: bool = False) -> None:
        rec = self._predicates.get(pid)
        if rec is None:
            return
        lr = 1.0 if exact else self.settings.predicate_centroid_learning_rate
        if embedding and any(embedding):
            if rec["centroid"]:
                rec["centroid"] = l2_normalize(
                    [(1 - lr) * a + lr * b for a, b in zip(rec["centroid"], embedding)]
                )
            else:
                rec["centroid"] = list(embedding)
        rec["count"] = int(rec["count"]) + 1
        with self.conn:
            self.conn.execute(
                "UPDATE predicates SET centroid=?, count=? WHERE predicate_id=?",
                (vec_to_bytes(rec["centroid"]), rec["count"], pid),
            )

    def predicate_functional(self, pid: str) -> bool:
        rec = self._predicates.get(pid)
        return bool(rec and rec["functional"])

    def set_predicate_functional(self, pid: str, functional: bool = True) -> None:
        rec = self._predicates.setdefault(pid, {"surface": "", "centroid": [], "count": 0, "functional": False})
        rec["functional"] = functional
        with self.conn:
            self.conn.execute("UPDATE predicates SET functional=? WHERE predicate_id=?", (1 if functional else 0, pid))

    # -- propositions ------------------------------------------------------ #
    def insert_proposition(self, prop: Proposition) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO propositions(prop_id, subject_id, predicate_id, predicate_surface, object_id, "
                "object_literal, polarity, modal, act, confidence, valid_from, valid_to, tx_from, tx_to, nli_state, "
                "source_turn, speaker, embedding, meta, safety_pinned, needs_reextraction) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    prop.prop_id, prop.subject_id, prop.predicate_id, prop.predicate_surface, prop.object_id,
                    prop.object_literal, prop.polarity, prop.modal, prop.act, prop.confidence,
                    prop.valid_from, prop.valid_to, prop.tx_from, prop.tx_to, prop.nli_state,
                    prop.source_turn, prop.speaker,
                    vec_to_bytes(prop.embedding) if prop.embedding else None,
                    json.dumps(prop.meta or {}),
                    1 if prop.safety_pinned else 0,
                    1 if prop.needs_reextraction else 0,
                ),
            )
        self.cache.put(("prop", prop.prop_id), prop)

    def get_proposition(self, prop_id: str) -> Optional[Proposition]:
        row = self.conn.execute("SELECT * FROM propositions WHERE prop_id=?", (prop_id,)).fetchone()
        return self._row_to_prop(row) if row else None

    def prop_embeddings(self, prop_ids: Sequence[str]) -> Dict[str, List[float]]:
        """Batch-load only the embeddings for a set of proposition ids."""
        ids = [i for i in prop_ids if i]
        out: Dict[str, List[float]] = {}
        for i in range(0, len(ids), 400):
            batch = ids[i : i + 400]
            q = "SELECT prop_id, embedding FROM propositions WHERE prop_id IN (%s)" % ",".join("?" * len(batch))
            for r in self.conn.execute(q, batch):
                if r["embedding"]:
                    out[r["prop_id"]] = bytes_to_vec(r["embedding"])
        return out

    @staticmethod
    def _row_to_prop(row: sqlite3.Row) -> Proposition:
        d = dict(row)
        d["meta"] = json.loads(d["meta"]) if d.get("meta") else {}
        d["embedding"] = bytes_to_vec(row["embedding"]) if row["embedding"] else []
        return Proposition.from_row(d)

    def active_props(self, subject_id: Optional[str] = None, predicate_id: Optional[str] = None,
                     include_disputed: bool = True) -> List[Proposition]:
        states = ("ACTIVE", "CONFIRMED", "DISPUTED") if include_disputed else ("ACTIVE", "CONFIRMED")
        q = "SELECT * FROM propositions WHERE tx_to IS NULL AND nli_state IN (%s)" % ",".join("?" * len(states))
        params: List[Any] = list(states)
        if subject_id:
            q += " AND subject_id=?"
            params.append(subject_id)
        if predicate_id:
            q += " AND predicate_id=?"
            params.append(predicate_id)
        return [self._row_to_prop(r) for r in self.conn.execute(q, params)]

    def props_as_of(self, valid_as_of: Optional[float] = None, tx_as_of: Optional[float] = None,
                    include_disputed: bool = True, include_superseded: bool = False) -> List[Proposition]:
        """Bitemporal slice.

        ``include_superseded=True`` returns every belief *known* at ``tx_as_of``
        (history), otherwise only the beliefs still current at that time.
        """
        tx = tx_as_of if tx_as_of is not None else time.time()
        q = "SELECT * FROM propositions WHERE tx_from <= ? AND nli_state != 'PENDING'"
        params: List[Any] = [tx]
        if not include_superseded:
            q += " AND (tx_to IS NULL OR ? < tx_to)"
            params.append(tx)
        if valid_as_of is not None:
            q += " AND valid_from <= ? AND (valid_to IS NULL OR ? < valid_to)"
            params.extend([valid_as_of, valid_as_of])
        if not include_disputed:
            q += " AND nli_state IN ('ACTIVE','CONFIRMED')"
        return [self._row_to_prop(r) for r in self.conn.execute(q, params)]

    def close_interval(self, prop_id: str, new_state: str, valid_to: Optional[float] = None,
                       tx_to: Optional[float] = None) -> None:
        with self.conn:
            if valid_to is not None and tx_to is not None:
                self.conn.execute(
                    "UPDATE propositions SET valid_to=?, tx_to=?, nli_state=? WHERE prop_id=?",
                    (valid_to, tx_to, new_state, prop_id),
                )
            elif valid_to is not None:
                self.conn.execute(
                    "UPDATE propositions SET valid_to=?, nli_state=? WHERE prop_id=?",
                    (valid_to, new_state, prop_id),
                )
            else:
                self.conn.execute("UPDATE propositions SET nli_state=? WHERE prop_id=?", (new_state, prop_id))
        self.cache.invalidate(("prop", prop_id))

    def reinforce(self, prop_id: str, bump: float = 0.08, state: str = "CONFIRMED") -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE propositions SET confidence=MIN(1.0, confidence+?), nli_state=? WHERE prop_id=?",
                (bump, state, prop_id),
            )
        self.cache.invalidate(("prop", prop_id))

    # -- safety pinning / fail-closed pending ------------------------------ #
    def set_safety_pinned(self, prop_id: str, pinned: bool = True) -> None:
        """Tag (or clear) the decay-exempt ``safety_pinned`` flag."""
        with self.conn:
            self.conn.execute(
                "UPDATE propositions SET safety_pinned=? WHERE prop_id=?", (1 if pinned else 0, prop_id)
            )
        self.cache.invalidate(("prop", prop_id))

    def safety_pinned_props(self, tx_as_of: Optional[float] = None) -> List[Proposition]:
        """All current safety-pinned beliefs (never decayed, always pinned)."""
        tx = tx_as_of if tx_as_of is not None else time.time()
        rows = self.conn.execute(
            "SELECT * FROM propositions WHERE safety_pinned=1 AND tx_from <= ? "
            "AND (tx_to IS NULL OR ? < tx_to) AND nli_state != 'PENDING'",
            (tx, tx),
        ).fetchall()
        return [self._row_to_prop(r) for r in rows]

    def pending_props(self) -> List[Proposition]:
        """Propositions stored fail-closed in the PENDING state."""
        rows = self.conn.execute(
            "SELECT * FROM propositions WHERE nli_state='PENDING' ORDER BY tx_from"
        ).fetchall()
        return [self._row_to_prop(r) for r in rows]

    def resolve_pending(self, prop_id: str, *, new_state: str = "ACTIVE",
                        needs_reextraction: bool = False) -> None:
        """Promote/close a PENDING row once a cleaner extraction arrives."""
        with self.conn:
            self.conn.execute(
                "UPDATE propositions SET nli_state=?, needs_reextraction=? WHERE prop_id=?",
                (new_state, 1 if needs_reextraction else 0, prop_id),
            )
        self.cache.invalidate(("prop", prop_id))

    # -- request traces (observability) ------------------------------------ #
    def record_request_trace(self, trace_id: str, kind: str, payload: Dict[str, Any],
                             session: str = "", ts: Optional[float] = None) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO request_traces(trace_id, ts, kind, session, payload) VALUES(?,?,?,?,?)",
                (trace_id, ts if ts is not None else time.time(), kind, session,
                 json.dumps(payload, default=str)),
            )

    def recent_request_traces(self, limit: int = 20) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM request_traces ORDER BY ts DESC LIMIT ?", (int(limit),)
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            try:
                payload = json.loads(r["payload"]) if r["payload"] else {}
            except json.JSONDecodeError:
                payload = {}
            out.append({
                "trace_id": r["trace_id"], "ts": r["ts"], "kind": r["kind"],
                "session": r["session"], "payload": payload,
            })
        return out

    # -- hyperedges -------------------------------------------------------- #
    def insert_hyperedge(self, edge: Hyperedge) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO hyperedges(edge_id, kind, label, weight, valid_from, valid_to, tx_from, tx_to, "
                "nli_state, meta) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (edge.edge_id, edge.kind, edge.label, edge.weight, edge.valid_from, edge.valid_to,
                 edge.tx_from, edge.tx_to, edge.nli_state, json.dumps(edge.meta or {})),
            )
            self.conn.execute("DELETE FROM hyperedge_members WHERE edge_id=?", (edge.edge_id,))
            self.conn.execute("DELETE FROM hyperedge_props WHERE edge_id=?", (edge.edge_id,))
            for m in edge.member_ids:
                self.conn.execute(
                    "INSERT INTO hyperedge_members(edge_id, entity_id, role) VALUES(?,?,?)", (edge.edge_id, m, "")
                )
            for p in edge.prop_ids:
                self.conn.execute("INSERT INTO hyperedge_props(edge_id, prop_id) VALUES(?,?)", (edge.edge_id, p))

    def edges_for_entities(self, entity_ids: Sequence[str], kinds: Optional[Sequence[str]] = None) -> List[Hyperedge]:
        if not entity_ids:
            return []
        q = (
            "SELECT DISTINCT h.* FROM hyperedges h JOIN hyperedge_members m ON m.edge_id=h.edge_id "
            "WHERE h.tx_to IS NULL AND m.entity_id IN (%s)" % ",".join("?" * len(entity_ids))
        )
        params: List[Any] = list(entity_ids)
        if kinds:
            q += " AND h.kind IN (%s)" % ",".join("?" * len(kinds))
            params.extend(kinds)
        return self._hydrate_edges(self.conn.execute(q, params).fetchall())

    def all_edges(self, kinds: Optional[Sequence[str]] = None) -> List[Hyperedge]:
        q = "SELECT * FROM hyperedges WHERE tx_to IS NULL"
        params: List[Any] = []
        if kinds:
            q += " AND kind IN (%s)" % ",".join("?" * len(kinds))
            params.extend(kinds)
        return self._hydrate_edges(self.conn.execute(q, params).fetchall())

    def _hydrate_edges(self, rows: Sequence[sqlite3.Row]) -> List[Hyperedge]:
        """Hydrate many hyperedges with a bounded number of queries.

        Members and proposition ids are fetched in a couple of batched ``IN``
        queries instead of two round-trips *per* edge -- the previous N+1 shape
        dominated ``query_context`` latency under concurrent WAL read load.
        """
        if not rows:
            return []
        edge_ids = [r["edge_id"] for r in rows]
        members: Dict[str, List[str]] = {eid: [] for eid in edge_ids}
        pids: Dict[str, List[str]] = {eid: [] for eid in edge_ids}
        for i in range(0, len(edge_ids), 400):
            batch = edge_ids[i : i + 400]
            ph = ",".join("?" * len(batch))
            for r in self.conn.execute(
                "SELECT edge_id, entity_id FROM hyperedge_members WHERE edge_id IN (%s)" % ph, batch
            ):
                members[r["edge_id"]].append(r["entity_id"])
            for r in self.conn.execute(
                "SELECT edge_id, prop_id FROM hyperedge_props WHERE edge_id IN (%s)" % ph, batch
            ):
                pids[r["edge_id"]].append(r["prop_id"])
        return [
            self._row_to_edge(r, members.get(r["edge_id"], []), pids.get(r["edge_id"], []))
            for r in rows
        ]

    def _row_to_edge(self, row: sqlite3.Row, members: Optional[List[str]] = None,
                     pids: Optional[List[str]] = None) -> Hyperedge:
        eid = row["edge_id"]
        if members is None:
            members = [r["entity_id"] for r in self.conn.execute(
                "SELECT entity_id FROM hyperedge_members WHERE edge_id=?", (eid,))]
        if pids is None:
            pids = [r["prop_id"] for r in self.conn.execute(
                "SELECT prop_id FROM hyperedge_props WHERE edge_id=?", (eid,))]
        return Hyperedge(
            edge_id=eid, kind=row["kind"], label=row["label"] or "", weight=row["weight"],
            valid_from=row["valid_from"], valid_to=row["valid_to"], tx_from=row["tx_from"], tx_to=row["tx_to"],
            nli_state=row["nli_state"], meta=json.loads(row["meta"]) if row["meta"] else {},
            member_ids=members, prop_ids=pids,
        )

    # -- conflicts & constraints ------------------------------------------- #
    def record_conflict(self, prop_a: str, prop_b: str, verdict: str, score: float, detail: str) -> str:
        cid = stable_id("cfl", prop_a, prop_b, verdict)
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO conflicts(conflict_id, prop_a, prop_b, verdict, score, detail, ts) "
                "VALUES(?,?,?,?,?,?,?)",
                (cid, prop_a, prop_b, verdict, score, detail, time.time()),
            )
        return cid

    def open_conflicts(self) -> List[Dict[str, Any]]:
        q = (
            "SELECT c.*, p1.subject_id s1, p1.predicate_surface pr1, p1.object_id o1, p1.object_literal l1, p1.nli_state st1, "
            "p2.object_id o2, p2.object_literal l2, p2.nli_state st2 "
            "FROM conflicts c JOIN propositions p1 ON p1.prop_id=c.prop_a "
            "JOIN propositions p2 ON p2.prop_id=c.prop_b "
            "WHERE p1.tx_to IS NULL AND p2.tx_to IS NULL AND c.verdict='CONTRADICT'"
        )
        return [dict(r) for r in self.conn.execute(q)]

    def add_constraint(self, constraint_id: str, predicate_id: str, kind: str, value: str,
                       source_turn: str, ts: float) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO constraints(constraint_id, predicate_id, kind, value, source_turn, ts) "
                "VALUES(?,?,?,?,?,?)",
                (constraint_id, predicate_id, kind, value, source_turn, ts),
            )

    def all_constraints(self) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM constraints ORDER BY ts ASC")]

    # -- episodes ---------------------------------------------------------- #
    def log_episode(self, turn_id: str, tx: float, valid_time: float, speaker: str, act: str,
                    text: str, entities: List[Dict[str, Any]], props: List[Dict[str, Any]],
                    user_id: str = "default") -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO episodes(turn_id, tx, valid_time, speaker, act, text, entities, props, user_id) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (turn_id, tx, valid_time, speaker, act, text, json.dumps(entities), json.dumps(props), user_id),
            )

    def put_episode_vectors(self, items: Sequence[Tuple[str, Sequence[float]]]) -> None:
        """Persist passage embeddings (float32) for episodes; replaces on conflict."""
        import array

        rows = []
        for tid, vec in items:
            if vec:
                rows.append((tid, len(vec), array.array("f", [float(x) for x in vec]).tobytes()))
        if rows:
            with self.conn:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO episode_vectors(turn_id, dim, vec) VALUES(?,?,?)", rows)

    def get_episode_vectors(self, dim: int) -> Dict[str, List[float]]:
        """All stored vectors of dimension ``dim`` (other dims belong to a previous backend)."""
        import array

        out: Dict[str, List[float]] = {}
        for r in self.conn.execute("SELECT turn_id, vec FROM episode_vectors WHERE dim = ?", (dim,)):
            a = array.array("f")
            a.frombytes(r["vec"])
            out[r["turn_id"]] = list(a)
        return out

    def recent_episodes(self, limit: int = 12, as_of_tx: Optional[float] = None,
                        user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if as_of_tx is not None:
            clauses.append("tx <= ?")
            params.append(as_of_tx)
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)
        rows = self.conn.execute(f"SELECT * FROM episodes{where} ORDER BY tx DESC LIMIT ?", params)
        out = []
        for r in rows:
            out.append({
                "turn_id": r["turn_id"], "tx": r["tx"], "valid_time": r["valid_time"],
                "speaker": r["speaker"], "act": r["act"], "text": r["text"],
                "entities": json.loads(r["entities"] or "[]"),
                "props": json.loads(r["props"] or "[]"),
            })
        return out

    def all_episodes(self, as_of_tx: Optional[float] = None, limit: int = 100000,
                     user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Every episode (oldest first) with the fields the compiler's relevance lane needs.

        ``user_id`` optionally restricts the slice to one owner (the ownership
        key enforced across storage, retrieval and cleanup); ``None`` reads all
        owners, preserving the single-tenant default.
        """
        cols = "turn_id, tx, valid_time, speaker, act, text"
        clauses: List[str] = []
        params: List[Any] = []
        if as_of_tx is not None:
            clauses.append("tx <= ?")
            params.append(as_of_tx)
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)
        rows = self.conn.execute(
            f"SELECT {cols} FROM episodes{where} ORDER BY tx ASC, rowid ASC LIMIT ?", params)
        return [{"turn_id": r["turn_id"], "tx": r["tx"], "valid_time": r["valid_time"],
                 "speaker": r["speaker"], "act": r["act"], "text": r["text"]} for r in rows]

    def purge_user(self, user_id: str) -> Dict[str, int]:
        """Delete every raw artifact owned by ``user_id`` (cleanup path).

        Scoped owner cleanup: removes the raw vault rows and the episode log
        for one ``user_id`` without touching other owners' data. Derived graph
        rows (entities / propositions) are shared within a session DB and are
        left in place -- whole-session isolation is achieved by deleting the DB
        (see :class:`SessionRegistry.reset`).
        """
        with self.conn:
            raw = self.conn.execute("DELETE FROM raw_vault WHERE user_id=?", (user_id,)).rowcount
            eps = self.conn.execute("DELETE FROM episodes WHERE user_id=?", (user_id,)).rowcount
        return {"raw_vault": int(raw or 0), "episodes": int(eps or 0)}

    # -- maintenance -------------------------------------------------------- #
    def checkpoint(self) -> None:
        try:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass

    def close(self) -> None:
        try:
            self.checkpoint()
        finally:
            self.conn.close()


class EntityResolver:
    """Thin facade over :meth:`BitemporalHypergraph.resolve_entity`."""

    def __init__(self, store: BitemporalHypergraph, settings: Settings) -> None:
        self.store = store
        self.settings = settings
        self.scorer = EntityMergeScorer.load(settings)

    def resolve(self, span: EntitySpan, tx: float) -> str:
        cid = self.store.resolve_entity(span, self.scorer, tx)
        span.canonical_id = cid
        return cid


def _len_ratio(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    if not la or not lb:
        return 0.0
    return min(la, lb) / max(la, lb)


def _script_signature(text: str) -> str:
    from .perception import script_of

    seen = []
    for ch in text:
        if ch.isalnum():
            s = script_of(ch)
            if s not in seen:
                seen.append(s)
    return "|".join(sorted(seen))


__all__ = [
    "ByteBudgetedLRUCache",
    "BitemporalHypergraph",
    "EntityResolver",
    "NLIStateMachine",
    "Verdict",
    "SCHEMA",
]
