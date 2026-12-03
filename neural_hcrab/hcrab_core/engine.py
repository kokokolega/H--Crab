"""Engine facade for Neural H-CRAB.

``NeuralHCrabEngine`` is the single entry point. It wires perception, the
bitemporal hypergraph and the context compiler together and exposes:

* :meth:`ingest_turn`    -- perceive + persist a conversational turn (0 tokens).
* :meth:`query_context`  -- compile a bounded ``ContextPacket`` (0 tokens).
* :meth:`query_as_of`    -- bitemporal time-travel snapshot.
* :meth:`online_feedback`-- correct beliefs / relabel acts / merge entities.

Guarantee: **zero external LLM API calls**. ``token_ledger`` stays at 0 forever;
every assertion in the test-suite checks this invariant.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..config.settings import Settings, get_settings
from ..omni.graph_hygiene import (
    CORRECTIVE_ACTS,
    NON_ASSERTIVE_ACTS,
    AdmissionGate,
    HygieneDecision,
    SafetyTagger,
    detect_correction_intent,
    normalize_key,
    split_correction,
    structural_split,
)
from ..omni.df_prior import DfPrior
from ..omni.verifier import ClaimVerifier
from .compiler import ContextCompiler, episode_embed_text
from .hypergraph import BitemporalHypergraph, EntityResolver, NLIStateMachine, Verdict
from .raw_vault import RawVault, normalize_user_id
from .perception import (
    CognitiveActHead,
    EmbeddingBackend,
    PerceptionPipeline,
    char_ngrams,
    get_embedding_backend,
    jaccard,
    normalize_text,
)
from .schemas import (
    ContextPacket,
    EntitySpan,
    Hyperedge,
    Proposition,
    TurnResult,
    new_turn_id,
    stable_id,
)


class NeuralHCrabEngine:
    """Zero-token multilingual bitemporal hypergraph memory engine."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        db_path: Optional[str] = None,
        models_dir: Optional[str] = None,
        embed_backend: Optional[EmbeddingBackend] = None,
    ) -> None:
        self.settings = settings or get_settings(db_path=db_path, models_dir=models_dir)
        if db_path:
            self.settings.db_path = db_path
        if models_dir:
            self.settings.models_dir = models_dir
        self.settings.ensure_dirs()

        # Resolve the embedding backend first so the cosine-threshold profile can
        # be calibrated to it *before* the store / NLI state machine snapshot
        # their thresholds. Dense neural encoders and the ``hash-ngram`` fallback
        # occupy very different similarity ranges; the ``hash`` profile equals the
        # dataclass defaults, so forcing the fallback reproduces the original
        # behaviour exactly.
        self.backend = embed_backend or get_embedding_backend(self.settings)
        self.settings.apply_backend_profile(self.backend.name)

        self.store = BitemporalHypergraph(self.settings)
        # Lossless raw vault: append-only, user-scoped log that keeps every
        # ingested turn verbatim, independent of the lossy derived graph.
        self.raw_vault = RawVault(self.store)
        self.act_head = CognitiveActHead.load(self.settings, self.backend.dim)
        self.pipeline = PerceptionPipeline(self.settings, backend=self.backend, act_head=self.act_head)
        self.compiler = ContextCompiler(self.settings, self.store, self.backend)
        self.resolver = EntityResolver(self.store, self.settings)
        self.nli = NLIStateMachine(self.settings)
        self.token_ledger = 0  # hard invariant: never incremented
        self._last_tx = 0.0

        # Graph hygiene (admission gate), safety pinning and post-generation
        # claim verification. All three are structural / statistic-only.
        self.hygiene = AdmissionGate(
            enabled=self.settings.hygiene_enabled,
            min_docs=self.settings.hygiene_min_docs,
            function_word_df_ratio=self.settings.hygiene_function_word_df_ratio,
            min_content_chars=self.settings.hygiene_min_content_chars,
            max_function_word_frac=self.settings.hygiene_max_function_word_frac,
            prior=(DfPrior.load(self.settings.head_file("df_prior.json"))
                   if self.settings.hygiene_df_prior_enabled else None),
            prior_zipf_threshold=self.settings.hygiene_df_prior_zipf_threshold,
            prior_always=self.settings.hygiene_df_prior_always,
        )
        # The compiler borrows the gate's *learned* function-word statistic so it
        # can recognise a relation-less predicate ("to", "your", "was so") and a
        # junk entity surface ("The", "Did") exactly the way ingestion does. The
        # compiler is constructed before the gate (it needs only the store /
        # backend), so the link is made here.
        self.compiler.gate = self.hygiene
        self.safety = SafetyTagger(enabled=self.settings.safety_pin_enabled,
                                   lexicon=self._load_safety_lexicon())
        self.verifier = ClaimVerifier(threshold=self.settings.verifier_support_threshold,
                                      enabled=self.settings.verifier_enabled)
        self._traces_enabled = True
        self._pending_watermark = -1

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    @property
    def backend_name(self) -> str:
        return f"{self.backend.name}:{self.backend.dim}d"

    def _next_tx(self) -> float:
        """Strictly increasing transaction clock (avoids float ties)."""
        now = time.time()
        self._last_tx = max(now, self._last_tx + 1e-4)
        return self._last_tx

    # ------------------------------------------------------------------ #
    # internal helpers
    # ------------------------------------------------------------------ #
    def _load_safety_lexicon(self) -> List[str]:
        """Load a *learned* safety lexicon (data file only -- never built in).

        Entries are taught at runtime via :meth:`SafetyTagger.teach` and may be
        persisted as ``models/safety_lexicon.json``. Absent that file the tagger
        relies solely on structural hints (see :class:`SafetyTagger`).
        """
        try:
            path = Path(self.settings.model_file("safety_lexicon.json"))
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [str(x) for x in data]
                if isinstance(data, dict) and isinstance(data.get("terms"), list):
                    return [str(x) for x in data["terms"]]
        except Exception:
            pass
        return []

    def _entity_surface(self, entity_id: str) -> str:
        """Stored display surface for a canonical entity id (``""`` if unknown)."""
        if not entity_id:
            return ""
        rec = self.store.get_entity(entity_id)
        return str(rec.get("surface", "")) if rec else ""

    def _resolve_surface(self, surface: str, tx: float) -> str:
        """Canonicalise a (possibly repaired) NP surface to an entity id.

        The admission gate hands the engine a *cleaned* subject/object string
        rather than a perception span, so it is re-resolved through the same
        embedding + surface scoring path as a normal mention.
        """
        surface = (surface or "").strip()
        if not surface:
            return ""
        digits = surface.replace(".", "").replace(",", "").replace(" ", "")
        span = EntitySpan(
            surface=surface,
            char_start=0,
            char_end=len(surface),
            entity_type="quantity" if digits.isdigit() else "term",
            salience=0.5,
            confidence=0.5,
            embedding=self.backend.encode_one(surface, mode="passage"),
        )
        return self.resolver.resolve(span, tx)

    def _restates_existing(self, perception: Any, df_lookup: Any, docs: int) -> bool:
        """True when any proposition of ``perception`` restates a *current* fact.

        Matching is exact on the normalised, gate-cleaned subject surface and the
        predicate surface -- deliberately conservative: a paraphrased relation is
        treated as a new assertion and left to the NLI machine, never forced.
        """
        existing = self.store.active_props()
        if not existing:
            return False
        for raw in perception.raw_propositions:
            subj = raw.subject_surface
            if not subj and isinstance(raw.subject_idx, int) and 0 <= raw.subject_idx < len(perception.entities):
                subj = perception.entities[raw.subject_idx].surface
            subj, pred = self.hygiene.repair_subject(subj or "", raw.predicate_surface,
                                                     df_lookup=df_lookup, doc_count=docs)
            subj_key = normalize_key(self.hygiene.clean_surface(subj, df_lookup, docs) or subj)
            pred_key = normalize_key(pred)
            if not subj_key:
                continue
            for p in existing:
                if (normalize_key(p.predicate_surface) == pred_key
                        and normalize_key(self._entity_surface(p.subject_id)) == subj_key):
                    return True
        return False

    def _record_trace(self, kind: str, payload: Dict[str, Any], session: str = "") -> None:
        """Persist a structured request trace (observability, item 6)."""
        if not self._traces_enabled:
            return
        try:
            tid = stable_id("trace", kind, payload.get("latency_ms", 0.0), time.time_ns())
            self.store.record_request_trace(tid, kind, payload, session=session)
        except Exception:
            pass

    def _cross_subject_conflicts(self, prop: Proposition) -> List[Verdict]:
        """Detect multi-speaker / cross-subject disputes (item 2).

        Two assertions about *one underlying relation* whose subjects differ are
        not independent facts when they are competing reports. Because
        canonicalisation keeps the reporting speakers distinct (``"Alice"`` vs
        ``"Bob"``), the exact-match NLI gate never compares them, so this scan
        looks for one of two structural signals on the *same* predicate whose
        objects diverge:

        * the two subject surfaces are near-identical (a speaker / reporting
          prefix canonicalisation failed to fold), or
        * the predicate is *composite* -- it embeds a clause (>= a threshold of
          content tokens, e.g. ``"reports the primary server is in"``) -- so two
          subjects asserting it are two sources reporting one shared relation.

        Either way a CONTRADICT verdict is raised so *both* rows are retained as
        DISPUTED with their source/speaker evidence intact. A light atomic
        predicate (``"lives in"``) is deliberately left alone: two people living
        in different places are independent facts, not a dispute.
        """
        verdicts: List[Verdict] = []
        pred = prop.predicate_id
        if not pred:
            return verdicts
        subj_a = normalize_key(self._entity_surface(prop.subject_id))
        if not subj_a:
            return verdicts
        thr = float(self.settings.claim_conflict_similarity)
        composite = (self._content_token_count(prop.predicate_surface or "")
                     >= self.settings.claim_conflict_predicate_min_tokens)
        for e in self.store.active_props(None, pred):
            if e.prop_id == prop.prop_id or e.subject_id == prop.subject_id:
                continue
            if self.nli.same_object(prop, e):
                continue
            subj_b = normalize_key(self._entity_surface(e.subject_id))
            if not subj_b:
                continue
            sim = jaccard(char_ngrams(subj_a, 3), char_ngrams(subj_b, 3))
            if sim >= thr or composite:
                verdicts.append(Verdict("CONTRADICT", e, max(thr, round(sim, 4)),
                                        "competing speaker reports"))
        return verdicts

    @staticmethod
    def _content_token_count(surface: str) -> int:
        """Tokens carrying at least one letter/number (structural, no lexicon)."""
        return len([w for w in (surface or "").split()
                    if any(c.isalpha() or c.isdigit() for c in w)])

    def reextract_pending(self) -> Dict[str, Any]:
        """Fail-closed follow-up pass (item 4).

        Re-perceives every PENDING utterance with the *current* corpus
        statistics. When a cleaner extraction now yields an admissible
        proposition the pending row is closed (state ``SUPERSEDED``) and the
        repaired belief is integrated normally; otherwise the row stays PENDING
        for a later pass.
        """
        pending = self.store.pending_props()
        out: Dict[str, Any] = {"scanned": len(pending), "resolved": 0, "still_pending": 0}
        for row in pending:
            raw_text = str((row.meta or {}).get("raw_utterance") or "").strip()
            if not raw_text:
                out["still_pending"] += 1
                continue
            tx = self._next_tx()
            df_lookup = self.store.df_lookup
            docs = self.store.doc_count()
            perception = self.pipeline.ingest(
                raw_text, speaker=row.speaker, turn_id=row.source_turn,
                df_lookup=df_lookup, doc_count=docs,
            )
            act = str(perception.act.get("act", "ASSERT"))
            admitted = 0
            for raw in perception.raw_propositions:
                subj_src = raw.subject_surface or self._entity_surface(
                    raw.subject_idx if isinstance(raw.subject_idx, str) else ""
                )
                if not subj_src:
                    continue
                pred_surface = raw.predicate_surface
                subj_src, pred_surface = self.hygiene.repair_subject(
                    subj_src, pred_surface, df_lookup=df_lookup, doc_count=docs)
                d_subj = self.hygiene.admit_entity(subj_src, df_lookup=df_lookup, doc_count=docs)
                if not d_subj.admitted:
                    continue
                obj_clean = ""
                obj_src = raw.object_surface or (raw.object_literal or "")
                if obj_src:
                    d_obj = self.hygiene.admit_entity(obj_src, df_lookup=df_lookup, doc_count=docs)
                    if not d_obj.admitted:
                        continue
                    obj_clean = d_obj.cleaned
                d_prop = self.hygiene.admit_proposition(
                    subject_surface=d_subj.cleaned, predicate_surface=pred_surface,
                    object_surface=obj_clean, act=act, df_lookup=df_lookup, doc_count=docs,
                )
                if not d_prop.admitted:
                    continue
                subject_id = self._resolve_surface(d_subj.cleaned, tx)
                predicate_id = self.store.resolve_predicate(pred_surface, raw.predicate_embedding)
                object_id = self._resolve_surface(obj_clean, tx) if obj_clean else None
                prop = Proposition(
                    prop_id=stable_id("prop", row.source_turn, subject_id, predicate_id,
                                      object_id or raw.object_literal or "", round(raw.polarity, 2)),
                    subject_id=subject_id, predicate_id=predicate_id,
                    predicate_surface=pred_surface, object_id=object_id,
                    object_literal=raw.object_literal, polarity=raw.polarity, modal=raw.modal,
                    act=act, confidence=raw.confidence, valid_from=row.valid_from, valid_to=None,
                    tx_from=tx, tx_to=None,
                    source_turn=row.source_turn, speaker=row.speaker, embedding=raw.embedding,
                    meta={"sentence": raw.sentence, "reextracted_from": row.prop_id},
                    safety_pinned=self.safety.classify(
                        hint=False, act=act, subject=d_subj.cleaned,
                        predicate=pred_surface, object_=obj_clean),
                )
                result = TurnResult(turn_id=row.source_turn, text=raw_text, speaker=row.speaker,
                                    tx_time=tx, valid_time=row.valid_from)
                self._integrate(prop, tx, result)
                admitted += 1
            if admitted:
                self.store.resolve_pending(row.prop_id, new_state="SUPERSEDED")
                out["resolved"] += 1
            else:
                out["still_pending"] += 1
        return out

    # ------------------------------------------------------------------ #
    def ingest_turn(
        self,
        text: str,
        *,
        speaker: str = "user",
        role: str = "user",
        valid_time: Optional[float] = None,
        turn_id: Optional[str] = None,
        structured_hints: Optional[Dict[str, Any]] = None,
        session: str = "",
        user_id: Optional[str] = None,
    ) -> TurnResult:
        t0 = time.perf_counter()
        hints = dict(structured_hints or {})
        tx = self._next_tx()
        valid = float(valid_time) if valid_time is not None else tx
        tid = turn_id or new_turn_id(f"{speaker}:{tx}")
        uid = normalize_user_id(user_id)
        df_lookup = self.store.df_lookup
        docs = self.store.doc_count()

        # Lossless raw vault (ownership-enforced): append the turn verbatim
        # *before* any lossy graph work and *before* the read-only early-return
        # below, so user **and** assistant/system turns are retained even when
        # the graph rejects every proposition they contained.
        self.raw_vault.append(
            user_id=uid, turn_id=tid, role=role, speaker=speaker, text=text,
            valid_time=valid, tx=tx, session=session,
            meta={"structured_hints": hints} if hints else None,
        )

        perception = self.pipeline.ingest(
            text,
            speaker=speaker,
            turn_id=tid,
            df_lookup=df_lookup,
            doc_count=docs,
            structured_hints=hints,
        )

        # Non-user roles (assistant / system / tool / ...) are strictly
        # **read-only**: they are still perceived so the caller receives a valid
        # ``TurnResult`` (acts, entities), but nothing is persisted and no graph
        # state is mutated -- no IDF bump, no entity/predicate resolution, no
        # proposition integration, no hyperedges, no episode log.
        if role != "user":
            result = TurnResult(
                turn_id=tid, text=text, speaker=speaker, tx_time=tx, valid_time=valid,
                entities=perception.entities,
                notes=list(perception.notes) + [f"read-only role={role!r}; no graph mutation"],
                acts=[{"act": perception.act.get("act"), "confidence": perception.act.get("act_confidence"),
                       "polarity": perception.act.get("polarity"), "modal": perception.act.get("modal")}],
            )
            result.latency_ms = (time.perf_counter() - t0) * 1000.0
            result.llm_tokens = self.token_ledger
            return result

        # ---- direct self-correction ------------------------------------- #
        # "Please correct: <clause>", "Correction: ...", "Actually, ..." amend a
        # prior belief. The amendment is re-perceived on its *substantive* clause
        # and forced to the CORRECT act so the NLI machine supersedes the old
        # belief, rather than storing a competing ACTIVE claim.
        act_raw = str(perception.act.get("act", "ASSERT"))
        corrective = False
        is_prefixed, tail = structural_split(text.strip())
        if is_prefixed:
            # A short "<prefix>: <clause>" is only a *correction* when the clause
            # restates a fact that already exists (same subject + relation).
            # Otherwise the prefix is ordinary content ("In Berlin, ...",
            # "Reminder: ...") and forcing CORRECT would silently supersede a
            # sibling fact (e.g. "speaks Spanish" -> "speaks French").
            if tail and normalize_key(tail) != normalize_key(text):
                amended = self.pipeline.ingest(
                    tail, speaker=speaker, turn_id=tid,
                    df_lookup=df_lookup, doc_count=docs, structured_hints=hints,
                )
                if self._restates_existing(amended, df_lookup, docs):
                    perception = amended
                    corrective = True
                    perception.act["act"] = "CORRECT"
                    perception.act["act_confidence"] = max(
                        float(perception.act.get("act_confidence", 0.5)), 0.95)
        elif act_raw in CORRECTIVE_ACTS:
            corrective = True
            perception.act["act_confidence"] = max(
                float(perception.act.get("act_confidence", 0.5)), 0.95)

        # update language-agnostic IDF statistics
        self.store.bump_df(t.norm for t in perception.tokens if t.kind in ("word", "char"))
        t_perceive = time.perf_counter()

        # 1) canonicalise entities
        canon: Dict[int, str] = {}
        span_surface: Dict[int, str] = {i: sp.surface for i, sp in enumerate(perception.entities)}
        for idx, span in enumerate(perception.entities):
            # Junk spans ("The", "What", "In") never become entity rows. This is
            # where the stored entity table gets polluted, so the admission gate
            # (learned df once warm, the cold-start prior before that) runs here.
            if not self.hygiene.admit_entity(span.surface, df_lookup=df_lookup, doc_count=docs).admitted:
                continue
            canon[idx] = self.resolver.resolve(span, tx)

        # 2) build propositions
        result = TurnResult(
            turn_id=tid, text=text, speaker=speaker, tx_time=tx, valid_time=valid,
            entities=[sp for i, sp in enumerate(perception.entities) if i in canon],
            notes=list(perception.notes),
            acts=[{"act": perception.act.get("act"), "confidence": perception.act.get("act_confidence"),
                   "polarity": perception.act.get("polarity"), "modal": perception.act.get("modal")}],
        )
        act = str(perception.act.get("act", "ASSERT"))
        kept_props: List[Proposition] = []
        rejections: List[Dict[str, Any]] = []

        for raw in perception.raw_propositions:
            # Entity rows the gate skipped have no canonical surface; fall back to the
            # raw span so the proposition-level repair/fallback can still decide.
            subj_src = (raw.subject_surface or self._entity_surface(canon.get(raw.subject_idx, ""))
                        or span_surface.get(raw.subject_idx, ""))
            if raw.object_surface:
                obj_src = raw.object_surface
            elif raw.object_idx is not None:
                obj_src = (self._entity_surface(canon.get(raw.object_idx, ""))
                           or span_surface.get(raw.object_idx, ""))
            else:
                obj_src = raw.object_literal or ""

            pred_surface = raw.predicate_surface
            subj_src, pred_surface = self.hygiene.repair_subject(
                subj_src, pred_surface, df_lookup=df_lookup, doc_count=docs)
            # -- admission gate (item 1) ---------------------------------- #
            d_subj = self.hygiene.admit_entity(subj_src, df_lookup=df_lookup, doc_count=docs)
            if (not d_subj.admitted and d_subj.reason == "function_word_only"
                    and docs < self.hygiene.min_docs and subj_src.strip()):
                # Cold start, subject is only prior-flagged function words and could
                # not be repaired ("I", "We", "My"). Rejecting would push a
                # first-person fact -- e.g. an allergy -- to PENDING, so keep the
                # raw subject: recall over precision until the corpus is warm.
                d_subj = HygieneDecision(True, "cold_unrepaired_subject",
                                         cleaned=subj_src.strip(), flags=["cold_unrepaired_subject"])
            if not d_subj.admitted:
                rejections.append({"stage": "entity:subject", "surface": subj_src, **d_subj.to_dict()})
                continue
            obj_clean = ""
            if obj_src:
                d_obj = self.hygiene.admit_entity(obj_src, df_lookup=df_lookup, doc_count=docs)
                if not d_obj.admitted:
                    rejections.append({"stage": "entity:object", "surface": obj_src, **d_obj.to_dict()})
                    continue
                obj_clean = d_obj.cleaned
            d_prop = self.hygiene.admit_proposition(
                subject_surface=d_subj.cleaned,
                predicate_surface=pred_surface,
                object_surface=obj_clean,
                act=act,
                df_lookup=df_lookup,
                doc_count=docs,
                keep_subject="cold_unrepaired_subject" in d_subj.flags,
            )
            if not d_prop.admitted:
                rejections.append({
                    "stage": "proposition", "subject": d_subj.cleaned,
                    "predicate": pred_surface, "object": obj_clean, **d_prop.to_dict(),
                })
                continue

            subject_id = self._resolve_surface(d_subj.cleaned, tx)
            predicate_id = self.store.resolve_predicate(pred_surface, raw.predicate_embedding)
            object_id = self._resolve_surface(obj_clean, tx) if obj_clean else None
            obj_key = object_id or raw.object_literal or ""
            pinned = self.safety.classify(
                hint=bool(hints.get("safety_pinned") or hints.get("safety")),
                act=act, subject=d_subj.cleaned,
                predicate=pred_surface, object_=obj_clean,
            )
            prop = Proposition(
                prop_id=stable_id("prop", tid, subject_id, predicate_id, obj_key, round(raw.polarity, 2)),
                subject_id=subject_id,
                predicate_id=predicate_id,
                predicate_surface=pred_surface,
                object_id=object_id,
                object_literal=raw.object_literal,
                polarity=raw.polarity,
                modal=raw.modal,
                act=act,
                confidence=raw.confidence,
                valid_from=valid,
                valid_to=None,
                tx_from=tx,
                tx_to=None,
                nli_state="ACTIVE",
                source_turn=tid,
                speaker=speaker,
                embedding=raw.embedding,
                meta={"sentence": raw.sentence, "chunks": len(perception.chunks)},
                safety_pinned=pinned,
            )
            self._integrate(prop, tx, result)
            if prop.prop_id in {p.prop_id for p in kept_props} or self.store.get_proposition(prop.prop_id):
                kept_props.append(prop)

        # -- fail-closed PENDING ingestion (item 4) ------------------------ #
        # If nothing admissible came out of the turn (extraction failed, all
        # candidates were rejected, or the turn carried no relation at all) the
        # utterance is *not* dropped: it is stored PENDING with the raw text so a
        # background pass can re-extract it once more context is available.
        if not kept_props and text.strip():
            pending = Proposition(
                prop_id=stable_id("prop", tid, "pending", normalize_key(text)),
                subject_id=stable_id("ent", "pending", normalize_key(text)),
                predicate_id=stable_id("pred", "pending_utterance"),
                predicate_surface="",
                object_id=None,
                object_literal=text.strip(),
                polarity=1.0,
                modal=str(perception.act.get("modal", "ASSERTED")),
                act=act,
                confidence=0.0,
                valid_from=valid, valid_to=None, tx_from=tx, tx_to=None,
                nli_state="PENDING",
                source_turn=tid, speaker=speaker,
                embedding=perception.embedding or [],
                meta={"raw_utterance": text, "reason": "no_admissible_proposition",
                      "hygiene_rejections": rejections[:8]},
                needs_reextraction=True,
            )
            self.store.insert_proposition(pending)
            kept_props.append(pending)
            result.propositions.append(pending)
            result.notes.append("fail-closed: stored as PENDING for re-extraction")

        t_integrate = time.perf_counter()

        # 3) constraints
        if act == "DEFINE_CONSTRAINT":
            for prop in kept_props:
                self.store.set_predicate_functional(prop.predicate_id, True)
                cid = stable_id("con", prop.predicate_id, "functional")
                self.store.add_constraint(cid, prop.predicate_id, "functional", "true", tid, tx)
                result.notes.append(f"constraint: predicate {prop.predicate_surface!r} declared functional")

        # 4) hyperedges
        edges = self._build_edges(tid, tx, valid, text, perception, canon, kept_props)
        for e in edges:
            self.store.insert_hyperedge(e)
        result.edges = edges

        # 5) episode log
        self.store.log_episode(
            tid, tx, valid, speaker, act, text,
            [e.to_dict() for e in perception.entities],
            [p.to_dict() for p in kept_props],
            user_id=uid,
        )
        # dense lane: one passage embedding per episode (the compiler backfills any
        # that are missing, e.g. DBs written before this column existed)
        if self.settings.context_episode_dense_weight > 0 and (text or "").strip():
            try:
                self.store.put_episode_vectors(
                    [(tid, self.backend.encode_one(episode_embed_text(speaker, text), mode="passage"))])
            except Exception:  # an embedding hiccup must never fail an ingest
                pass
        result.propositions = kept_props
        result.latency_ms = (time.perf_counter() - t0) * 1000.0
        result.llm_tokens = self.token_ledger
        result.trace = {
            "kind": "ingest", "act": act, "speaker": speaker, "corrective": bool(corrective),
            "entities": len(perception.entities), "propositions": len(kept_props),
            "hygiene": {
                "candidates": len(perception.raw_propositions),
                "rejected": len(rejections),
                "rejections": rejections,
            },
            "hygiene_rejections": rejections,
            "state_verdicts": list(result.conflicts),
            "states": {
                "active": sum(1 for p in kept_props if p.nli_state in ("ACTIVE", "CONFIRMED")),
                "disputed": sum(1 for p in kept_props if p.nli_state == "DISPUTED"),
                "hypothetical": sum(1 for p in kept_props if p.nli_state == "HYPOTHETICAL"),
                "pending": sum(1 for p in kept_props if p.nli_state == "PENDING"),
            },
            "safety_pinned": sum(1 for p in kept_props if p.safety_pinned),
            "pending": sum(1 for p in kept_props if p.nli_state == "PENDING"),
            "stages": {
                "perceive_ms": round((t_perceive - t0) * 1000.0, 3),
                "integrate_ms": round((t_integrate - t_perceive) * 1000.0, 3),
                "finalize_ms": round((time.perf_counter() - t_integrate) * 1000.0, 3),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            },
            "token_ledger": {
                "external_llm_tokens": self.token_ledger,
                "perception_tokens": len(perception.tokens),
                "propositions": len(kept_props),
            },
            "latency_ms": round(result.latency_ms, 3),
        }
        self._record_trace("ingest", result.trace, session=session)
        return result

    # ------------------------------------------------------------------ #
    def _integrate(self, prop: Proposition, tx: float, result: TurnResult) -> None:
        """Run the NLI state machine and persist the resulting belief graph."""
        act = prop.act
        if act in NON_ASSERTIVE_ACTS:
            # Questions / requests / meta / hypotheses and constraint
            # declarations are recorded for provenance but never promoted to a
            # current-state belief: they must not surface in ZONE A as if they
            # were asserted facts.
            prop.nli_state = "HYPOTHETICAL"
            self.store.insert_proposition(prop)
            result.propositions.append(prop)
            return

        existing = self.store.active_props(prop.subject_id, prop.predicate_id)
        functional = self.store.predicate_functional(prop.predicate_id)
        verdicts = self.nli.evaluate(prop, existing, prop.embedding or [], functional)
        # Multi-speaker / cross-subject reports of the same relation are
        # disputes even though canonicalisation keeps their subjects distinct.
        verdicts.extend(self._cross_subject_conflicts(prop))

        entail_existing: Optional[Proposition] = None
        for v in verdicts:
            if v.verdict == "ENTAIL" and v.score >= self.settings.nli_entailment_threshold - 0.2:
                entail_existing = v.existing
                break

        if entail_existing is not None:
            self.store.reinforce(entail_existing.prop_id, bump=0.06, state="CONFIRMED")
            merged = self.store.get_proposition(entail_existing.prop_id)
            if merged:
                merged.meta = dict(merged.meta or {})
                supports = merged.meta.setdefault("supports", [])
                supports.append({"turn": prop.source_turn, "tx": tx})
                self.store.insert_proposition(merged)
                result.propositions.append(merged)
            result.conflicts.append({
                "verdict": "ENTAIL", "existing": entail_existing.prop_id, "new": prop.prop_id,
                "score": round(0.9, 4), "detail": "reinforced existing belief",
            })
            return

        # insert the new belief
        disputed = any(v.verdict == "CONTRADICT" for v in verdicts)
        prop.nli_state = "DISPUTED" if disputed else "ACTIVE"
        self.store.insert_proposition(prop)
        result.propositions.append(prop)

        for v in verdicts:
            if v.verdict == "SUPERSEDE":
                self.store.close_interval(v.existing.prop_id, "SUPERSEDED",
                                          valid_to=prop.valid_from, tx_to=tx)
                result.conflicts.append({
                    "verdict": "SUPERSEDE", "existing": v.existing.prop_id, "new": prop.prop_id,
                    "score": round(v.score, 4), "detail": v.detail,
                })
            elif v.verdict == "CONTRADICT":
                self.store.close_interval(v.existing.prop_id, "DISPUTED")
                cid = self.store.record_conflict(v.existing.prop_id, prop.prop_id, "CONTRADICT", v.score, v.detail)
                result.conflicts.append({
                    "verdict": "CONTRADICT", "conflict_id": cid, "existing": v.existing.prop_id,
                    "new": prop.prop_id, "score": round(v.score, 4), "detail": v.detail,
                })
            elif v.verdict == "RETRACT":
                self.store.close_interval(v.existing.prop_id, "RETRACTED",
                                          valid_to=prop.valid_from, tx_to=tx)
                result.conflicts.append({
                    "verdict": "RETRACT", "existing": v.existing.prop_id, "new": prop.prop_id,
                    "score": round(v.score, 4), "detail": v.detail,
                })

    # ------------------------------------------------------------------ #
    def _build_edges(
        self,
        tid: str,
        tx: float,
        valid: float,
        text: str,
        perception: PerceptionResult,
        canon: Dict[int, str],
        props: Sequence[Proposition],
    ) -> List[Hyperedge]:
        edges: List[Hyperedge] = []
        for p in props:
            if p.object_id:
                edges.append(Hyperedge(
                    edge_id=stable_id("edge", tid, "rel", p.prop_id),
                    kind="relation",
                    member_ids=[p.subject_id, p.object_id],
                    prop_ids=[p.prop_id],
                    label=f"{p.predicate_surface}",
                    weight=float(p.confidence),
                    valid_from=valid, tx_from=tx, nli_state=p.nli_state,
                ))
        member_ids = [cid for cid in canon.values() if cid]
        if member_ids:
            edges.append(Hyperedge(
                edge_id=stable_id("edge", tid, "event"),
                kind="event",
                member_ids=sorted(set(member_ids)),
                prop_ids=[p.prop_id for p in props],
                label=(text.strip().replace("\n", " ")[:80] or "turn"),
                weight=1.0,
                valid_from=valid, tx_from=tx,
            ))
        if perception.code is not None:
            code_members = []
            for e in perception.code.entities:
                norm = normalize_text(e.surface)
                eid = stable_id("ent", norm)
                code_members.append(eid)
            if code_members:
                edges.append(Hyperedge(
                    edge_id=stable_id("edge", tid, "code"),
                    kind="code",
                    member_ids=sorted(set(code_members)),
                    prop_ids=[],
                    label=f"code:{len(perception.code.relations)}",
                    valid_from=valid, tx_from=tx,
                    meta={"relations": perception.code.relations[:50]},
                ))
        return edges

    # ------------------------------------------------------------------ #
    def query_context(
        self,
        query: str,
        *,
        max_tokens: Optional[int] = None,
        as_of_valid: Optional[float] = None,
        as_of_tx: Optional[float] = None,
    ) -> ContextPacket:
        # Fail-closed follow-up: a query is the natural "later pass" at which a
        # PENDING utterance can be re-extracted now that more corpus statistics
        # (and possibly more context) exist. Guarded by a doc-count watermark so
        # repeated queries over an unchanged store stay cheap.
        docs = self.store.doc_count()
        if docs != self._pending_watermark:
            self._pending_watermark = docs
            try:
                self.reextract_pending()
            except Exception:
                pass
        packet = self.compiler.compile(
            query, as_of_valid=as_of_valid, as_of_tx=as_of_tx, max_tokens=max_tokens
        )
        assert packet.token_estimate <= (max_tokens or self.settings.max_context_tokens), (
            "context budget violated"
        )
        return packet

    # ------------------------------------------------------------------ #
    def query_as_of(self, valid_time: Optional[float] = None,
                    tx_time: Optional[float] = None,
                    include_superseded: bool = False) -> Dict[str, Any]:
        tx = tx_time if tx_time is not None else self._next_tx()
        props = self.store.props_as_of(valid_time, tx, include_superseded=include_superseded)
        surfaces = self.compiler._surfaces_for([p.subject_id for p in props] +
                                               [p.object_id for p in props if p.object_id])
        preds = {pid: rec["surface"] for pid, rec in self.store._predicates.items()}
        edges = [e for e in self.store.all_edges()]
        return {
            "as_of_valid": valid_time,
            "as_of_tx": tx,
            "propositions": [
                {
                    **p.to_dict(),
                    "subject": surfaces.get(p.subject_id, p.subject_id),
                    "predicate": preds.get(p.predicate_id, p.predicate_surface),
                    "object": surfaces.get(p.object_id or "", p.object_id or p.object_literal or ""),
                }
                for p in props
            ],
            "edges": [e.to_dict() for e in edges],
            "constraints": self.store.all_constraints(),
            "stats": self.store.stats(),
        }

    # ------------------------------------------------------------------ #
    def aggregate(self, subject: Optional[str] = None, predicate: Optional[str] = None) -> Dict[str, Any]:
        """Count active beliefs grouped by object (language-agnostic aggregation)."""
        subj_id = pred_id = None
        if subject:
            row = self.store.conn.execute(
                "SELECT entity_id FROM entities WHERE surface_norm=?", (normalize_text(subject),)
            ).fetchone()
            subj_id = row["entity_id"] if row else None
        if predicate:
            found = [pid for pid, rec in self.store._predicates.items()
                     if normalize_text(str(rec["surface"])) == normalize_text(predicate)]
            pred_id = found[0] if found else None
        props = self.store.active_props(subj_id, pred_id)
        groups: Dict[str, int] = {}
        for p in props:
            key = p.object_id or p.object_literal or "(none)"
            groups[key] = groups.get(key, 0) + 1
        surfaces = self.compiler._surfaces_for(list(groups.keys()))
        return {
            "total": len(props),
            "groups": {surfaces.get(k, k): v for k, v in groups.items()},
            "raw_groups": groups,
            "propositions": [p.to_dict() for p in props],
        }

    # ------------------------------------------------------------------ #
    def online_feedback(self, feedback: Dict[str, Any]) -> Dict[str, Any]:
        """Apply a correction signal and (optionally) adapt the lite head.

        Supported ``op`` values: ``retract_prop``, ``confirm_prop``,
        ``correct_object``, ``merge_entities``, ``relabel_act``,
        ``mark_functional``, ``teach_act``.
        """
        op = str(feedback.get("op", "")).lower()
        out: Dict[str, Any] = {"op": op, "applied": False}

        if op == "retract_prop":
            pid = feedback.get("prop_id", "")
            if self.store.get_proposition(pid):
                self.store.close_interval(pid, "RETRACTED", tx_to=self._next_tx())
                out.update(applied=True, prop_id=pid)

        elif op == "confirm_prop":
            pid = feedback.get("prop_id", "")
            if self.store.get_proposition(pid):
                self.store.reinforce(pid, bump=float(feedback.get("bump", 0.1)))
                out.update(applied=True, prop_id=pid)

        elif op == "correct_object":
            pid = feedback.get("prop_id", "")
            new_object = str(feedback.get("object", ""))
            old = self.store.get_proposition(pid)
            if old:
                norm = normalize_text(new_object)
                row = self.store.conn.execute(
                    "SELECT entity_id FROM entities WHERE surface_norm=?", (norm,)
                ).fetchone()
                new_id = row["entity_id"] if row else stable_id("ent", norm)
                if not row:
                    with self.store.conn:
                        self.store.conn.execute(
                            "INSERT INTO entities(entity_id, surface, surface_norm, entity_type, embedding, "
                            "salience, mentions, first_tx, last_tx) VALUES(?,?,?,?,?,?,?,?,?)",
                            (new_id, new_object, norm, "term", None, 0.5, 1, self._last_tx, self._last_tx),
                        )
                        self.store.conn.execute(
                            "INSERT OR IGNORE INTO entity_alias(alias_norm, entity_id) VALUES(?,?)", (norm, new_id)
                        )
                new_prop = Proposition(**{**old.__dict__, "prop_id": stable_id("prop", old.prop_id, new_id),
                                          "object_id": new_id, "object_literal": new_object,
                                          "confidence": min(1.0, old.confidence + 0.1)})
                self.store.close_interval(pid, "SUPERSEDED", valid_to=old.valid_from, tx_to=self._next_tx())
                self.store.insert_proposition(new_prop)
                out.update(applied=True, prop_id=new_prop.prop_id)

        elif op == "merge_entities":
            a, b = feedback.get("into", ""), feedback.get("from", "")
            if a and b:
                with self.store.conn:
                    self.store.conn.execute(
                        "UPDATE propositions SET subject_id=? WHERE subject_id=?", (a, b))
                    self.store.conn.execute(
                        "UPDATE propositions SET object_id=? WHERE object_id=?", (a, b))
                    self.store.conn.execute("UPDATE entity_alias SET entity_id=? WHERE entity_id=?", (a, b))
                    self.store.conn.execute("DELETE FROM entities WHERE entity_id=?", (b,))
                    self.store.conn.execute(
                        "INSERT OR IGNORE INTO entity_alias(alias_norm, entity_id) SELECT surface_norm, ? FROM entities WHERE entity_id=?",
                        (a, a))
                out.update(applied=True, merged_into=a, merged_from=b)

        elif op == "relabel_act":
            act = str(feedback.get("act", ""))
            text = str(feedback.get("text", ""))
            if text and act:
                out.update(applied=self._adapt_lite_head({"text": text, "act": act,
                                                          "lr": feedback.get("lr", 0.15)}))
            else:
                out.update(applied=False, note="relabel_act requires 'text' and 'act'")

        elif op == "mark_functional":
            pid = feedback.get("predicate_id", "")
            if not pid and feedback.get("predicate_surface"):
                pid = self.store.resolve_predicate(str(feedback["predicate_surface"]), [])
            if pid:
                self.store.set_predicate_functional(pid, bool(feedback.get("functional", True)))
                out.update(applied=True, predicate_id=pid)

        elif op == "pin_safety":
            # Teach (or un-teach) the data-driven safety lexicon so matching
            # facts are tagged ``safety_pinned`` and become decay-exempt.
            term = str(feedback.get("term", ""))
            if term:
                if feedback.get("unlearn"):
                    self.safety.forget(term)
                else:
                    self.safety.teach(term)
                out.update(applied=True, term=normalize_key(term),
                           lexicon=self.safety.lexicon())

        elif op == "teach_act":
            out.update(applied=self._adapt_lite_head(feedback))

        if out.get("applied"):
            self._persist_heads()
        return out

    def _adapt_lite_head(self, feedback: Dict[str, Any]) -> bool:
        """One SGD step on the linear act head from a labelled example."""
        head = self.act_head
        if head.backend == "torch" and head._torch_model is not None:  # pragma: no cover
            return False
        text = str(feedback.get("text", ""))
        target = str(feedback.get("act", ""))
        if not text or target not in head.act_names:
            return False
        _tokens, _ctx, _sent, utt, feats = self.pipeline.analyze(text)
        x = list(utt[: head.dim]) + list(feats[: head.feat_dim])
        x += [0.0] * max(0, head.in_dim - len(x))
        logits = [sum(w * xi for w, xi in zip(row, x)) + head.act_b[i] for i, row in enumerate(head.act_W)]
        m = max(logits)
        exps = [pow(2.718281828459045, v - m) for v in logits]
        s = sum(exps)
        probs = [e / s for e in exps]
        lr = float(feedback.get("lr", 0.15))
        for i in range(len(head.act_W)):
            g = probs[i] - (1.0 if head.act_names[i] == target else 0.0)
            for j in range(len(x)):
                head.act_W[i][j] -= lr * g * x[j]
            head.act_b[i] -= lr * g
        return True

    def _persist_heads(self) -> None:
        path = Path(self.settings.model_file(self.settings.cognitive_act_head_lite))
        try:
            payload = {
                "dim": self.act_head.dim,
                "act_names": self.act_head.act_names,
                "act_W": self.act_head.act_W,
                "act_b": self.act_head.act_b,
                "pol_w": self.act_head.pol_w,
                "pol_b": self.act_head.pol_b,
                "modal_W": self.act_head.modal_W,
                "modal_b": self.act_head.modal_b,
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass

    # ------------------------------------------------------------------ #
    def stats(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_name,
            "act_head": self.act_head.backend,
            "token_ledger": self.token_ledger,
            "max_context_tokens": self.settings.max_context_tokens,
            "cache_max_mb": self.settings.cache_max_mb,
            **self.store.stats(),
        }

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "NeuralHCrabEngine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


__all__ = ["NeuralHCrabEngine"]
