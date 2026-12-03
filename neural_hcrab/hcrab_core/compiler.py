"""3-zone submodular context compiler for Neural H-CRAB.

The compiler turns the whole bitemporal hypergraph into a *strictly bounded*
prompt payload (default ``max_context_tokens = 1500``) laid out in three zones:

* **Zone A -- Identity & Current State.** The queried entities and their
  currently-believed (``tx_to IS NULL``) values. Always attempted first.
* **Zone B -- Task-Relevant Evidence.** Historically relevant propositions and
  hyperedges chosen with a **submodular** coverage objective over query aspects
  (diminishing returns discourage redundancy).
* **Zone C -- Episodic & Constraints.** Recent turns, declared constraints and
  open disputes -- the guard-rails an LLM needs to answer safely.

Selection is greedy with a 1-1/e approximation guarantee and a hard token
budget enforced with a language-agnostic :func:`estimate_token_count`.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..config.settings import Settings, estimate_token_count
from .perception import (
    EmbeddingBackend,
    Token,
    cosine,
    l2_normalize,
    mean_vec,
    tokenize,
)
from .hypergraph import BitemporalHypergraph
from .schemas import ContextPacket, Hyperedge, Proposition

# Belief states that may stand as a *current-state* fact in ZONE A. Questions,
# requests, meta turns and hypotheses are stored HYPOTHETICAL and must never
# masquerade as an asserted, currently-believed value.
_CURRENT_STATES = frozenset({"ACTIVE", "CONFIRMED", "DISPUTED"})


@dataclass
class _Item:
    key: str
    zone: str
    text: str
    cost: int
    embedding: List[float] = field(default_factory=list)
    quality: float = 0.0
    kind: str = "prop"
    payload: Dict[str, Any] = field(default_factory=dict)


def episode_embed_text(speaker: Optional[str], text: str) -> str:
    """Text embedded for an episode (speaker name kept: queries often name the speaker)."""
    t = (text or "").replace("\n", " ").strip()[:512]
    return f"{speaker}: {t}" if speaker else t


def _fmt_day(ts: Optional[float]) -> str:
    """Natural-language date ("8 May 2023"); portable (no ``%-d``, which Windows lacks)."""
    if ts is None:
        return "undated"
    try:
        dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
        return f"{dt.day} {dt.strftime('%B %Y')}"
    except (OverflowError, OSError, ValueError):
        return f"{float(ts):.0f}"


def _fmt_time(ts: Optional[float]) -> str:
    if ts is None:
        return "open"
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
    except (OverflowError, OSError, ValueError):
        return f"{float(ts):.0f}"


def _event_day(p: Proposition) -> str:
    """Natural-language date for a proposition's *world* time, or ``""``.

    Only a **genuine** event date is surfaced. When no valid time is supplied the
    engine defaults ``valid_from`` to the ingest clock (``tx_from``); rendering
    that wall-clock stamp leaks internal metadata that is meaningless to a
    question (the ``valid 2026-12-02 ...`` artifact). A real backfilled event
    time differs from the belief clock and *is* worth surfacing so temporal
    questions stay answerable.
    """
    if p.valid_from is None or p.valid_from == p.tx_from:
        return ""
    return _fmt_day(p.valid_from)


class ContextCompiler:
    """Compile a bounded, provenance-tracked :class:`ContextPacket`."""

    def __init__(self, settings: Settings, store: BitemporalHypergraph,
                 backend: EmbeddingBackend, gate: Optional[Any] = None) -> None:
        self.settings = settings
        self.store = store
        self.backend = backend
        # The admission gate (when supplied) lends its *learned* function-word
        # statistic so the compiler can recognise a relation-less predicate
        # (``to``, ``your``, ``was so``) exactly the way ingestion does.
        self.gate = gate
        # BM25 index over episodes, rebuilt only when the episode log changes.
        self._ep_sig: Optional[tuple] = None
        self._ep_index: Dict[str, Any] = {}
        # dense side: stacked passage vectors, rebuilt when the log or backend changes
        self._ep_vec_sig: Optional[tuple] = None
        self._ep_vec: Any = None

    # ---------------------------------------------------------------- #
    def _is_functional(self, surface: str) -> bool:
        """True when ``surface`` is made up *entirely* of learned function words.

        A predicate like ``to`` / ``your`` / ``was so`` carries no relation: it is
        extraction bleed, not a fact. Uses the same corpus-statistical (or
        cold-start prior) test ingestion uses, so it stays language-agnostic. An
        empty surface counts as functional.
        """
        surface = (surface or "").strip()
        if not surface:
            return True
        if self.gate is not None:
            try:
                frac = self.gate.function_word_frac(
                    surface, self.store.df_lookup, self.store.doc_count())
                return frac >= self.gate.max_function_word_frac
            except Exception:  # pragma: no cover - defensive
                pass
        return not self._content_tokens(surface)

    # ---------------------------------------------------------------- #
    # episodic relevance lane (query-aware raw-turn retrieval)
    # ---------------------------------------------------------------- #
    _EP_WORD = re.compile(r"[^\W_]+", re.UNICODE)

    def _episode_dense_scores(self, eps: List[Dict[str, Any]], q_emb: Sequence[float]) -> Optional[List[float]]:
        """Cosine of the query against every episode's passage vector (backfilling gaps)."""
        dim = len(q_emb)
        if not dim or not any(q_emb):
            return None
        sig = (len(eps), eps[-1]["turn_id"], dim)
        if sig != self._ep_vec_sig:
            have = self.store.get_episode_vectors(dim)
            missing = [e for e in eps if e["turn_id"] not in have]
            for a in range(0, len(missing), 64):  # DBs written before the dense lane existed
                chunk = missing[a:a + 64]
                vecs = self.backend.encode([episode_embed_text(e["speaker"], e["text"]) for e in chunk],
                                           mode="passage")
                self.store.put_episode_vectors([(e["turn_id"], v) for e, v in zip(chunk, vecs)])
                have.update({e["turn_id"]: v for e, v in zip(chunk, vecs)})
            rows = [have.get(e["turn_id"]) or [0.0] * dim for e in eps]
            try:
                import numpy as np

                m = np.asarray(rows, dtype="float32")
                m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
                self._ep_vec = m
            except ImportError:  # pure-python fallback (slower, same result)
                self._ep_vec = [[x / (math.sqrt(sum(y * y for y in r)) or 1.0) for x in r] for r in rows]
            self._ep_vec_sig = sig
        qn = math.sqrt(sum(x * x for x in q_emb)) or 1.0
        try:
            import numpy as np

            if isinstance(self._ep_vec, np.ndarray):
                return (self._ep_vec @ (np.asarray(q_emb, dtype="float32") / qn)).tolist()
        except ImportError:
            pass
        return [sum(a * b for a, b in zip(r, q_emb)) / qn for r in self._ep_vec]

    def _relevant_episodes(self, query: str, as_of_tx: Optional[float], k: int, recent_k: int,
                           q_emb: Optional[Sequence[float]] = None) -> List[Dict[str, Any]]:
        """Top-``k`` episodes for ``query`` (BM25 + dense, RRF-fused) plus the ``recent_k`` newest.

        Facts extracted into the graph are lossy on casual dialogue; the raw turn is the
        ground truth a reader can still answer from, so the episodic zone must be
        *query-aware*, not merely recent. BM25 (Unicode tokens, corpus-local IDF, no word
        lists) catches exact terms; the dense ranking catches paraphrase and morphology
        BM25 cannot. Fused with reciprocal-rank fusion, so no score calibration across
        the two scales is needed. Each dict carries ``score`` in ``[0, 1]`` (max-normalised
        fused score; 0 for recency-only picks).
        """
        eps = self.store.all_episodes(as_of_tx)
        if not eps:
            return []
        sig = (len(eps), eps[-1]["turn_id"], as_of_tx)
        if sig != self._ep_sig:
            docs = [Counter(self._EP_WORD.findall(f"{e['speaker'] or ''} {e['text'] or ''}".lower())) for e in eps]
            lens = [sum(d.values()) for d in docs]
            df: Counter = Counter()
            for d in docs:
                df.update(d.keys())
            self._ep_index = {"docs": docs, "lens": lens, "df": df,
                              "avg": (sum(lens) / len(lens)) if lens else 1.0}
            self._ep_sig = sig
        ix = self._ep_index
        n, avg = len(eps), max(float(ix["avg"]), 1e-9)
        q = set(self._EP_WORD.findall((query or "").lower()))
        k1, b = 1.5, 0.75
        bm25: List[Tuple[float, int]] = []
        for i, d in enumerate(ix["docs"]):
            sc = 0.0
            for w in q:
                f = d.get(w, 0)
                if not f:
                    continue
                dfw = ix["df"][w]
                sc += math.log(1.0 + (n - dfw + 0.5) / (dfw + 0.5)) * f * (k1 + 1) / (
                    f + k1 * (1 - b + b * ix["lens"][i] / avg))
            if sc > 0:
                bm25.append((sc, i))
        bm25.sort(key=lambda x: (-x[0], -x[1]))

        s = self.settings
        rrf_k = max(1, int(getattr(s, "context_episode_rrf_k", 60)))
        dense_w = float(getattr(s, "context_episode_dense_weight", 0.0))
        fused: Dict[int, float] = {i: 1.0 / (rrf_k + r) for r, (_sc, i) in enumerate(bm25, 1)}
        if dense_w > 0 and q_emb is not None:
            sims = self._episode_dense_scores(eps, q_emb)
            if sims is not None:
                top = sorted(range(n), key=lambda i: (-sims[i], -i))[: int(getattr(s, "context_episode_dense_topn", 50))]
                for r, i in enumerate(top, 1):
                    fused[i] = fused.get(i, 0.0) + dense_w / (rrf_k + r)
        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], -kv[0]))[: max(0, k)]
        best = ranked[0][1] if ranked else 1.0
        chosen: Dict[int, float] = {i: sc / best for i, sc in ranked}
        for i in range(max(0, n - recent_k), n):
            chosen.setdefault(i, 0.0)
        out = []
        for i in sorted(chosen):
            e = dict(eps[i])
            e["score"] = chosen[i]
            out.append(e)
        return out

    def _episode_line(self, ep: Dict[str, Any]) -> str:
        text = (ep["text"] or "").replace("\n", " ").strip()
        if len(text) > 400:
            text = text[:397] + "..."
        # Show the event's own (valid) time, not the ingest wall-clock: an imported or
        # backfilled conversation must read as when it happened. The opaque turn id and
        # the act label are provenance, not content: they cost ~20 tokens a line and
        # live in ``ContextPacket.provenance`` instead.
        when = ep["valid_time"] if ep.get("valid_time") is not None else ep["tx"]
        who = f" {ep['speaker']}" if ep.get("speaker") else ""
        return f"- turn ({_fmt_day(when)}){who}: \"{text}\""

    # ---------------------------------------------------------------- #
    def compile(
        self,
        query: str,
        *,
        as_of_valid: Optional[float] = None,
        as_of_tx: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> ContextPacket:
        s = self.settings
        budget = int(max_tokens or s.max_context_tokens)
        q_emb = self.backend.encode_one(query, mode="query") if query.strip() else [0.0] * self.backend.dim
        aspects, aspect_w = self._query_aspects(query)

        props = self.store.props_as_of(as_of_valid, as_of_tx)
        surfaces = self._load_surfaces(props)
        pred_surfaces = self._load_predicates()
        # Propositions stored before the gate rejected relation-less triples carry an
        # empty-surface predicate; never render them (they print as raw ``pred_<hash>``).
        empty_pids = {pid for pid, rec in self.store._predicates.items() if not rec["surface"]}
        if empty_pids:
            props = [p for p in props if p.predicate_id not in empty_pids]
        # Questions / requests / hypotheses / meta turns are stored HYPOTHETICAL --
        # they were never promoted to belief, so they are provenance, not evidence.
        # Rendering one as a fact leaks a raw triple (e.g. ``IV (state=HYPOTHETICAL)``)
        # into the MEMORY block; drop them from every zone.
        props = [p for p in props if p.nli_state != "HYPOTHETICAL"]
        # A predicate made *entirely* of learned function words ("to", "was so",
        # "your") with no object is extraction bleed, not a relation -- it renders
        # as ``- Melanie | to |`` and clutters the packet. (A bare copula such as
        # ``is``/``in`` *with* an object is a valid relation and is kept: the gate
        # deliberately admits it, so the filter requires the object to be absent.)
        if self.gate is not None:
            props = [
                p for p in props
                if not (not (p.object_id or p.object_literal) and self._is_functional(
                    pred_surfaces.get(p.predicate_id, p.predicate_surface or "")))
            ]
        # Hydrate all hyperedges once and pre-fetch every referenced proposition
        # embedding in a single batched query (avoids per-edge / per-prop N+1).
        edges = self.store.all_edges()
        edge_prop_emb = self.store.prop_embeddings([pid for e in edges for pid in e.prop_ids])

        q_entity_ids = self._match_query_entities(query, q_emb)
        q_ent_set = set(q_entity_ids)
        provenance: List[str] = []

        # ---------------- reserved lane: query-relevant raw turns --------- #
        ep_items: List[_Item] = []
        ep_used = 0
        ep_budget = int(budget * float(getattr(s, "context_episode_ratio", 0.0))) if query.strip() else 0
        if ep_budget > 0:
            hits = [e for e in self._relevant_episodes(query, as_of_tx, k=24, recent_k=0, q_emb=q_emb) if e["score"] > 0]
            hits.sort(key=lambda e: -e["score"])
            for ep in hits:
                line = self._episode_line(ep)
                cost = estimate_token_count(line)
                if ep_used + cost > ep_budget:
                    continue
                ep_items.append(_Item(f"turn:{ep['turn_id']}", "C", line, cost, [], 0.0, "episode", ep))
                ep_used += cost
            ep_items.sort(key=lambda it: float(it.payload["tx"]))  # chronological for the reader
        budget_full = budget
        budget = budget - ep_used  # zones A/B/C share what the lane did not use

        # ---------------- Zone A: identity & current state ---------------- #
        q_tokens = self._content_tokens(query)
        # Safety-pinned facts (allergies, medical constraints, hard
        # prohibitions) are decay-exempt and always promoted to current state
        # regardless of the query (item 3).
        pinned_ids = {p.prop_id for p in self.store.safety_pinned_props(as_of_tx)}

        zone_a_budget = max(1, int(budget * s.context_zone_a_ratio))
        a_items: List[_Item] = []
        for eid in q_entity_ids:
            rec = self.store.get_entity(eid)
            if not rec:
                continue
            # A "current state" row must name a content-bearing entity. A surface
            # made only of function words ("The", "Did") is a perception artifact,
            # not identity, and wastes Zone A.
            if self._is_functional(rec["surface"]):
                continue
            card = f"- Entity: {rec['surface']} (type={rec['entity_type']}, mentions={rec['mentions']})"
            a_items.append(_Item(f"ent:{eid}", "A", card, estimate_token_count(card),
                                 rec.get("embedding", []), 0.9, "entity", {"entity_id": eid}))
        for p in props:
            if p.nli_state not in _CURRENT_STATES:
                # A question / hypothesis is provenance, not current state.
                continue
            pinned = bool(p.safety_pinned) or p.prop_id in pinned_ids
            if pinned:
                rel = 1.0
            else:
                lex = self._lexical_relevance(q_tokens, self._prop_tokens(p, surfaces, pred_surfaces))
                # A proposition is relevant when the query lexically overlaps it
                # *or* when it concerns a query-matched entity (subject/object).
                # The entity link keeps focused queries like "Where does Alice
                # live?" surfacing the Alice fact even when surface tokens differ
                # ("live" vs "lives"); the lexical floor weeds out unrelated
                # current-state rows that share neither.
                entity_linked = (p.subject_id in q_entity_ids) or bool(
                    p.object_id and p.object_id in q_entity_ids
                )
                rel = max(lex, 0.5) if entity_linked else lex
                if rel < s.zone_a_relevance_floor:
                    # Unrelated proposition: keep it out of the focused packet.
                    continue
            line = self._render_prop(p, surfaces, pred_surfaces, zone="A")
            if pinned:
                line += "  [safety_pinned]"
            a_items.append(_Item(f"prop:{p.prop_id}", "A", line, estimate_token_count(line),
                                 p.embedding or [], 0.55 + 0.45 * rel, "prop",
                                 {"prop_id": p.prop_id, "safety_pinned": pinned}))
        a_items.sort(key=lambda it: -it.quality)
        zone_a, used_a = self._greedy_fill(a_items, zone_a_budget, min_items=s.context_min_items_per_zone)
        used = sum(it.cost for it in zone_a)
        seen_keys = {it.key for it in zone_a}

        # ---------------- Zone B: submodular evidence --------------------- #
        remaining = budget - used
        zone_b_budget = max(1, int(budget * s.context_zone_b_ratio)) + max(0, zone_a_budget - used)
        zone_b_budget = min(remaining, zone_b_budget)
        b_items: List[_Item] = []
        for p in props:
            key = f"prop:{p.prop_id}"
            if key in seen_keys:
                continue
            line = self._render_prop(p, surfaces, pred_surfaces, zone="B")
            quality = 0.35 * float(p.confidence) + 0.25 * (1.0 if p.nli_state in ("ACTIVE", "CONFIRMED") else 0.4)
            b_items.append(_Item(key, "B", line, estimate_token_count(line), p.embedding or [], quality,
                                 "prop", {"prop_id": p.prop_id, "subject_id": p.subject_id}))
        seen_edge_labels: set = set()
        for e in edges:
            key = f"edge:{e.edge_id}"
            if key in seen_keys:
                continue
            label = (e.label or "").strip() or " ".join(surfaces.get(m, m) for m in e.member_ids)
            # An edge whose label is pure function words (``- (relation) is``,
            # ``- (relation) to``) states no relation at all -- it is extraction
            # bleed that would otherwise flood the evidence zone and crowd out
            # real facts. Drop it (the same learned statistic ingestion uses).
            if self._is_functional(label):
                continue
            linked = bool(q_ent_set.intersection(e.member_ids))
            # A relation edge renders only its predicate surface, so it is worth
            # a line only when it is tied to what the query is about. Otherwise
            # the evidence lane fills with background chatter ("- (relation)
            # great", "- (relation) years") that crowds out real evidence -- the
            # design's "prioritize entity-matched hyperedges over unrelated
            # background events". Unlinked background relations are dropped; the
            # raw turns that carry them survive in the episodic lane.
            if e.kind == "relation" and not linked:
                continue
            # Deduplicate identical edges (``- (relation) lives in`` repeated once
            # per mention) so the bounded budget is spent on distinct evidence.
            dedup = (e.kind, label)
            if dedup in seen_edge_labels:
                continue
            seen_edge_labels.add(dedup)
            line = f"- ({e.kind}) {label}"
            emb = self._edge_embedding(e, edge_prop_emb)
            b_items.append(_Item(key, "B", line, estimate_token_count(line), emb, 0.3, "edge",
                                 {"edge_id": e.edge_id}))
        zone_b, _ = self._submodular_select(b_items, aspects, aspect_w, zone_b_budget, seen_keys)
        used += sum(it.cost for it in zone_b)
        seen_keys.update(it.key for it in zone_b)

        # ---------------- Zone C: episodic & constraints ------------------ #
        remaining = budget - used
        zone_c_budget = min(remaining, max(1, int(budget * s.context_zone_c_ratio)) + max(0, budget - used - remaining))
        zone_c: List[_Item] = []

        for con in self.store.all_constraints():
            pred_surface = pred_surfaces.get(con["predicate_id"], con["predicate_id"])
            line = f"- constraint: predicate '{pred_surface}' is {con['kind']}={con['value']}"
            zone_c.append(_Item(f"con:{con['constraint_id']}", "C", line, estimate_token_count(line),
                                [], 0.8, "constraint", con))
        conflict_rows = self.store.open_conflicts()[:6]
        # Object slots are opaque ``ent_<hash>`` handles; resolve them to their
        # surfaces so a dispute reads as a fact ("Frankfurt vs Virginia") rather
        # than leaking internal ids into the MEMORY block.
        conflict_ids = {i for c in conflict_rows for i in (c["s1"], c["o1"], c["o2"]) if i}
        conflict_surfaces = self._surfaces_for(sorted(conflict_ids)) if conflict_ids else {}
        for c in conflict_rows:
            # A dispute whose relation is itself function-word bleed ("Wow") is
            # noise, not a genuine disagreement about a belief.
            if self._is_functional(c["pr1"] or ""):
                continue
            o1 = conflict_surfaces.get(c["o1"]) or c["l1"] or ""
            o2 = conflict_surfaces.get(c["o2"]) or c["l2"] or ""
            if not o1 and not o2:
                continue  # "? vs ?" carries no information; never spend budget on it
            subj = conflict_surfaces.get(c["s1"]) or surfaces.get(c["s1"], c["s1"])
            line = (f"- dispute: {subj} | {c['pr1']} | {o1 or '?'} vs {o2 or '?'}")
            # Only disputes that touch the query: a stale, unrelated dispute is noise.
            if (c["s1"] not in q_entity_ids
                    and self._lexical_relevance(q_tokens, self._content_tokens(line)) <= 0):
                continue
            zone_c.append(_Item(f"cfl:{c['conflict_id']}", "C", line, estimate_token_count(line),
                                [], 0.7, "dispute", c))
        have = {it.key for it in ep_items}
        for ep in self.store.recent_episodes(limit=2, as_of_tx=as_of_tx):  # continuity
            if f"turn:{ep['turn_id']}" in have:
                continue
            line = self._episode_line(ep)
            recency = 1.0 / (1.0 + max(0.0, (time.time() - float(ep["tx"]))) / 3600.0)
            zone_c.append(_Item(f"turn:{ep['turn_id']}", "C", line, estimate_token_count(line),
                                self.backend.encode_one(ep["text"] or "") if ep["text"] else [],
                                0.25 + 0.3 * recency, "episode", ep))

        c_keep, _ = self._submodular_select(zone_c, aspects, aspect_w, zone_c_budget, seen_keys)
        zone_c_items = ep_items + c_keep
        used += sum(it.cost for it in c_keep) + ep_used
        budget = budget_full

        # ---------------- render ------------------------------------------ #
        a_lines = [it.text for it in zone_a]
        b_lines = [it.text for it in zone_b]
        c_lines = [it.text for it in zone_c_items]
        rendered = self._render(a_lines, b_lines, c_lines, as_of_valid, as_of_tx)
        est = estimate_token_count(rendered)
        notes: List[str] = []
        if est > budget:
            rendered, est = self._truncate(rendered, budget)
            notes.append(f"hard-truncated to {budget} tokens")

        for it in zone_a + zone_b + zone_c_items:
            provenance.append(it.key)

        return ContextPacket(
            zone_a_identity="\n".join(a_lines),
            zone_b_evidence="\n".join(b_lines),
            zone_c_episodic="\n".join(c_lines),
            rendered=rendered,
            token_estimate=est,
            entities=[self.store.get_entity(e) or {} for e in q_entity_ids],
            propositions=[it.payload for it in zone_a + zone_b if it.kind == "prop"],
            constraints=[it.payload for it in zone_c_items if it.kind == "constraint"],
            disputes=[it.payload for it in zone_c_items if it.kind == "dispute"],
            as_of_valid=as_of_valid,
            as_of_tx=as_of_tx,
            provenance=provenance,
            notes=notes + [f"budget={budget} used={est} zones=A{len(a_lines)}/B{len(b_lines)}/C{len(c_lines)}"],
        )

    # ---------------------------------------------------------------- #
    # selection helpers
    # ---------------------------------------------------------------- #
    def _greedy_fill(self, items: Sequence[_Item], budget: int, min_items: int = 0) -> Tuple[List[_Item], int]:
        chosen: List[_Item] = []
        used = 0
        for it in items:
            if used + it.cost > budget and len(chosen) >= min_items:
                continue
            if used + it.cost > budget and len(chosen) < min_items:
                # force at least min_items by allowing a single over-budget card
                pass
            chosen.append(it)
            used += it.cost
        return chosen, used

    def _submodular_select(
        self,
        items: Sequence[_Item],
        aspects: Sequence[List[float]],
        aspect_w: Sequence[float],
        budget: int,
        excluded: set,
    ) -> Tuple[List[_Item], int]:
        pool = [it for it in items if it.key not in excluded and it.cost <= budget]
        # Pre-compute each candidate's similarity to every query aspect once.
        # An item's marginal gain only ever shrinks as coverage grows, so the
        # per-aspect cosine is invariant across greedy rounds -- caching these
        # floats removes the O(rounds x candidates x aspects) recomputation
        # without changing which items are selected.
        n_aspects = len(aspects)
        sims: List[Optional[List[float]]] = [
            ([cosine(a, it.embedding) for a in aspects] if (it.embedding and n_aspects) else None)
            for it in pool
        ]
        covered = [0.0] * n_aspects
        chosen: List[_Item] = []
        used = 0
        while pool:
            best_i = -1
            best_ratio = 0.0
            for idx in range(len(pool)):
                it = pool[idx]
                if used + it.cost > budget:
                    continue
                gain = 0.0
                s = sims[idx]
                if s is not None:
                    for i in range(n_aspects):
                        sim = s[i]
                        if sim > covered[i]:
                            gain += aspect_w[i] * (sim - covered[i])
                gain += 0.35 * it.quality
                ratio = gain / max(1, it.cost)
                if ratio > best_ratio:
                    best_ratio, best_i = ratio, idx
            if best_i < 0 or best_ratio <= 1e-9:
                break
            chosen.append(pool.pop(best_i))
            s = sims.pop(best_i)
            used += chosen[-1].cost
            if s is not None:
                for i in range(n_aspects):
                    if s[i] > covered[i]:
                        covered[i] = s[i]
        if not chosen:  # fall back to best-effort fill by quality
            chosen, used = self._greedy_fill(sorted(pool, key=lambda it: -it.quality), budget)
        return chosen, used

    # ---------------------------------------------------------------- #
    # rendering helpers
    # ---------------------------------------------------------------- #
    def _render_prop(self, p: Proposition, surfaces: Dict[str, str], preds: Dict[str, str], zone: str) -> str:
        subj = surfaces.get(p.subject_id, p.subject_id or "?")
        pred = preds.get(p.predicate_id, p.predicate_surface or p.predicate_id)
        obj = surfaces.get(p.object_id or "", p.object_id or p.object_literal or "")
        pol = "-" if p.polarity < 0 else ""
        line = f"- {subj} | {pred} | {pol}{obj}".rstrip()
        if zone == "A":
            return f"{line}  (state={p.nli_state}, conf={p.confidence:.2f})"
        # ZONE B -- historical evidence lane. Surface the belief *state* so the
        # reader can weigh the row, but never the raw internal valid-time stamp
        # (a wall-clock ingest time is noise). A genuine event date is rendered in
        # natural language; a superseded row additionally names the day it stopped
        # holding so a knowledge-update is unambiguous.
        suffix = f"state={p.nli_state}"
        day = _event_day(p)
        if day:
            suffix = f"{day}; {suffix}"
        if p.nli_state == "SUPERSEDED" and p.valid_to is not None and p.valid_to != p.tx_to:
            suffix += f"; until {_fmt_day(p.valid_to)}"
        return f"{line}  ({suffix})"

    def _render(self, a: List[str], b: List[str], c: List[str],
                as_of_valid: Optional[float], as_of_tx: Optional[float]) -> str:
        parts: List[str] = []
        header = "### MEMORY (Neural H-CRAB)"
        if as_of_valid is not None or as_of_tx is not None:
            header += f" [as_of_valid={_fmt_time(as_of_valid)} as_of_tx={_fmt_time(as_of_tx)}]"
        parts.append(header)
        parts.append("[ZONE A :: IDENTITY & CURRENT STATE]")
        parts.extend(a or ["- (none)"])
        parts.append("[ZONE B :: TASK-RELEVANT EVIDENCE]")
        parts.extend(b or ["- (none)"])
        parts.append("[ZONE C :: EPISODIC & CONSTRAINTS]")
        parts.extend(c or ["- (none)"])
        return "\n".join(parts)

    @staticmethod
    def _truncate(text: str, budget: int) -> Tuple[str, int]:
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if estimate_token_count(text[:mid]) <= budget:
                lo = mid
            else:
                hi = mid - 1
        out = text[:lo]
        return out, estimate_token_count(out)

    # ---------------------------------------------------------------- #
    # query understanding
    # ---------------------------------------------------------------- #
    def _content_tokens(self, text: str) -> set:
        """Content-bearing tokens of ``text`` (learned function words removed).

        A token is *function-like* when it recurs across a large fraction of the
        corpus (document-frequency statistic only -- no word list). With a small
        corpus the test is inert and every token counts as content, so relevance
        degrades gracefully to plain token overlap.
        """
        s = self.settings
        n_docs = self.store.doc_count()
        out: set = set()
        for tok in tokenize(text):
            if tok.kind not in ("word", "char"):
                continue
            w = tok.norm
            if not w:
                continue
            # One learned statistic for the whole engine: when the gate is
            # available its function-word test (local df, reinforced by the
            # cold-start prior) decides whether a token carries content. Sharing
            # it means a query function word ("when", "the") can never be treated
            # as a content token and drag a junk entity into the packet -- the
            # same rule ingestion used to reject it.
            if self.gate is not None:
                if self.gate.function_word(w, self.store.df_lookup, n_docs):
                    continue
            else:
                df = self.store.df_lookup(w)
                if (n_docs >= s.hygiene_min_docs and df >= 3
                        and (df / float(max(1, n_docs))) >= s.hygiene_function_word_df_ratio):
                    continue
            out.add(w)
        return out

    def _prop_tokens(self, p: Proposition, surfaces: Dict[str, str], preds: Dict[str, str]) -> set:
        parts = [
            surfaces.get(p.subject_id, ""),
            preds.get(p.predicate_id, p.predicate_surface or ""),
            surfaces.get(p.object_id or "", ""),
            p.object_literal or "",
        ]
        return self._content_tokens(" ".join(x for x in parts if x))

    @staticmethod
    def _lexical_relevance(q_tokens: set, prop_tokens: set) -> float:
        """Jaccard overlap of content tokens between query and proposition.

        Embedding cosine is *not* used here: with the deterministic hash-ngram
        fallback adjacent-token cosines are uniformly high, so cosine cannot
        separate a relevant fact from an unrelated one. Token overlap is
        language-agnostic and structural.
        """
        if not q_tokens or not prop_tokens:
            return 0.0
        inter = len(q_tokens & prop_tokens)
        if not inter:
            return 0.0
        return inter / len(q_tokens | prop_tokens)

    def _query_aspects(self, query: str) -> Tuple[List[List[float]], List[float]]:
        toks = [t for t in tokenize(query) if t.kind in ("word", "char")]
        if not toks:
            return [], []
        embs = self.backend.encode([t.norm for t in toks])
        aspects: List[List[float]] = []
        weights: List[float] = []
        seen: List[List[float]] = []
        for t, e in zip(toks, embs):
            if any(cosine(e, s) > 0.98 for s in seen):
                continue
            seen.append(e)
            idf = self.store.df_lookup(t.norm)
            w = 1.0 / (1.0 + idf * 0.15)
            aspects.append(e)
            weights.append(w)
            if len(aspects) >= 14:
                break
        wsum = sum(weights) or 1.0
        return aspects, [w / wsum for w in weights]

    def _match_query_entities(self, query: str, q_emb: Sequence[float], top_k: int = 6) -> List[str]:
        s = self.settings
        # Match on *content* tokens only: a query function word ("did", "when")
        # must never drag in the junk entity a cold-start turn minted for it.
        toks = self._content_tokens(query)
        ids: List[str] = []
        if toks:
            q = "SELECT DISTINCT entity_id FROM entity_alias WHERE alias_norm IN (%s)" % ",".join(
                "?" * len(toks)
            )
            ids.extend(r["entity_id"] for r in self.store.conn.execute(q, list(toks)))
        # vector fallback / ranking
        scored: List[Tuple[float, str]] = []
        if q_emb and any(q_emb):
            for eid, emb in list(self.store._entity_index.items()):
                if emb:
                    scored.append((cosine(q_emb, emb), eid))
        scored.sort(reverse=True)
        for cos, eid in scored:
            if cos < s.entity_merge_threshold:
                break
            if eid not in ids:
                ids.append(eid)
            if len(ids) >= top_k:
                break
        return ids[:top_k]

    def _load_surfaces(self, props: Sequence[Proposition]) -> Dict[str, str]:
        ids = set()
        for p in props:
            ids.add(p.subject_id)
            if p.object_id:
                ids.add(p.object_id)
        return self._surfaces_for(ids)

    def _surfaces_for(self, ids: Sequence[str]) -> Dict[str, str]:
        ids = [i for i in ids if i]
        if not ids:
            return {}
        out: Dict[str, str] = {}
        for i in range(0, len(ids), 400):
            batch = ids[i : i + 400]
            q = "SELECT entity_id, surface FROM entities WHERE entity_id IN (%s)" % ",".join("?" * len(batch))
            for r in self.store.conn.execute(q, batch):
                out[r["entity_id"]] = r["surface"]
        return out

    def _load_predicates(self) -> Dict[str, str]:
        return {
            pid: (rec["surface"] or pid) for pid, rec in self.store._predicates.items()
        }

    def _edge_embedding(self, edge: Hyperedge, emb_map: Optional[Dict[str, List[float]]] = None) -> List[float]:
        embs = []
        for pid in edge.prop_ids:
            if emb_map is not None:
                emb = emb_map.get(pid)
            else:
                p = self.store.get_proposition(pid)
                emb = p.embedding if p else None
            if emb:
                embs.append(emb)
        if embs:
            return l2_normalize(mean_vec(embs, self.backend.dim))
        return []


__all__ = ["ContextCompiler"]
