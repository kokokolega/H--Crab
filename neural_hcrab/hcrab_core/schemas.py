"""Core data schemas for the Neural H-CRAB engine.

All identifiers are content-addressed (blake2b) so the same perception output
maps to the same id across processes -- this keeps the bitemporal hypergraph
deterministic and replayable without any LLM call.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------------- #
# Controlled vocabularies (learned/trainable, never language-specific)
# --------------------------------------------------------------------------- #
ACTS: tuple = (
    "ASSERT",           # neutral factual statement
    "DENY",             # negation of a proposition
    "QUESTION",         # information request
    "REQUEST",          # instruction / command
    "CORRECT",          # amends a previously stored belief
    "RETRACT",          # withdraws a previously stored belief
    "CONFIRM",          # explicit agreement with a stored belief
    "HYPOTHESIZE",      # speculation / hypothetical
    "DEFINE_CONSTRAINT",  # declares a rule (e.g. functional relation)
    "META",             # meta discourse / small talk
)

NLI_STATES: tuple = (
    "ACTIVE",       # stored and currently believed
    "SUPERSEDED",   # replaced by a newer valid-time interval
    "DISPUTED",     # contradicted by an equally-valid belief
    "RETRACTED",    # withdrawn by the source
    "HYPOTHETICAL",  # never promoted to belief
    "CONFIRMED",    # reinforced by repetition/confirmation
    "PENDING",      # extraction failed/low-confidence; awaiting re-extraction
)

EDGE_KINDS: tuple = ("relation", "event", "constraint", "aggregate", "code")


def stable_id(prefix: str, *parts: Any) -> str:
    """Deterministic, collision-resistant identifier."""
    h = hashlib.blake2b(digest_size=10)
    h.update(prefix.encode("utf-8"))
    for p in parts:
        h.update(b"\x1f")
        h.update(str(p).encode("utf-8"))
    return f"{prefix}_{h.hexdigest()}"


def new_turn_id(seed: Optional[str] = None) -> str:
    return stable_id("turn", seed if seed is not None else time.time_ns())


# --------------------------------------------------------------------------- #
# Perception-level schemas
# --------------------------------------------------------------------------- #
@dataclass
class EntitySpan:
    """A mention of an entity inside a turn, resolved to a canonical id."""

    surface: str
    char_start: int
    char_end: int
    entity_type: str = "UNK"
    canonical_id: str = ""
    salience: float = 0.0
    confidence: float = 0.0
    embedding: Optional[List[float]] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "surface": self.surface,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "entity_type": self.entity_type,
            "canonical_id": self.canonical_id,
            "salience": round(float(self.salience), 6),
            "confidence": round(float(self.confidence), 6),
            "attributes": self.attributes,
        }
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EntitySpan":
        return cls(
            surface=d["surface"],
            char_start=int(d.get("char_start", 0)),
            char_end=int(d.get("char_end", 0)),
            entity_type=d.get("entity_type", "UNK"),
            canonical_id=d.get("canonical_id", ""),
            salience=float(d.get("salience", 0.0)),
            confidence=float(d.get("confidence", 0.0)),
            attributes=dict(d.get("attributes", {})),
        )


@dataclass
class Proposition:
    """A single bitemporal, scored remark of the form (s, p, o)."""

    prop_id: str
    subject_id: str
    predicate_id: str
    predicate_surface: str = ""
    object_id: Optional[str] = None
    object_literal: Optional[str] = None
    polarity: float = 1.0
    modal: str = "ASSERTED"
    act: str = "ASSERT"
    confidence: float = 0.5
    valid_from: float = 0.0
    valid_to: Optional[float] = None
    tx_from: float = 0.0
    tx_to: Optional[float] = None
    nli_state: str = "ACTIVE"
    source_turn: str = ""
    speaker: str = ""
    embedding: Optional[List[float]] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    # -- hygiene / safety / fail-closed provenance --------------------------
    safety_pinned: bool = False       # decay-exempt critical fact (allergy, ...)
    needs_reextraction: bool = False  # stored PENDING; awaiting a cleaner pass

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prop_id": self.prop_id,
            "subject_id": self.subject_id,
            "predicate_id": self.predicate_id,
            "predicate_surface": self.predicate_surface,
            "object_id": self.object_id,
            "object_literal": self.object_literal,
            "polarity": round(float(self.polarity), 6),
            "modal": self.modal,
            "act": self.act,
            "confidence": round(float(self.confidence), 6),
            "valid_from": float(self.valid_from),
            "valid_to": None if self.valid_to is None else float(self.valid_to),
            "tx_from": float(self.tx_from),
            "tx_to": None if self.tx_to is None else float(self.tx_to),
            "nli_state": self.nli_state,
            "source_turn": self.source_turn,
            "speaker": self.speaker,
            "safety_pinned": bool(self.safety_pinned),
            "needs_reextraction": bool(self.needs_reextraction),
            "meta": self.meta,
        }

    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "Proposition":
        return cls(
            prop_id=row["prop_id"],
            subject_id=row["subject_id"],
            predicate_id=row["predicate_id"],
            predicate_surface=row.get("predicate_surface", ""),
            object_id=row.get("object_id"),
            object_literal=row.get("object_literal"),
            polarity=float(row.get("polarity", 1.0)),
            modal=row.get("modal", "ASSERTED"),
            act=row.get("act", "ASSERT"),
            confidence=float(row.get("confidence", 0.5)),
            valid_from=float(row.get("valid_from", 0.0)),
            valid_to=row.get("valid_to"),
            tx_from=float(row.get("tx_from", 0.0)),
            tx_to=row.get("tx_to"),
            nli_state=row.get("nli_state", "ACTIVE"),
            source_turn=row.get("source_turn", ""),
            speaker=row.get("speaker", ""),
            meta=dict(row.get("meta", {}) or {}),
            safety_pinned=bool(row.get("safety_pinned", 0)),
            needs_reextraction=bool(row.get("needs_reextraction", 0)),
        )


@dataclass
class Hyperedge:
    """An n-ary bitemporal link between entities / propositions."""

    edge_id: str
    kind: str = "relation"
    member_ids: List[str] = field(default_factory=list)
    prop_ids: List[str] = field(default_factory=list)
    weight: float = 1.0
    valid_from: float = 0.0
    valid_to: Optional[float] = None
    tx_from: float = 0.0
    tx_to: Optional[float] = None
    nli_state: str = "ACTIVE"
    label: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "kind": self.kind,
            "member_ids": list(self.member_ids),
            "prop_ids": list(self.prop_ids),
            "weight": round(float(self.weight), 6),
            "valid_from": float(self.valid_from),
            "valid_to": None if self.valid_to is None else float(self.valid_to),
            "tx_from": float(self.tx_from),
            "tx_to": None if self.tx_to is None else float(self.tx_to),
            "nli_state": self.nli_state,
            "label": self.label,
            "meta": self.meta,
        }


# --------------------------------------------------------------------------- #
# Engine-level schemas
# --------------------------------------------------------------------------- #
@dataclass
class ContextPacket:
    """A strictly bounded, 3-zone prompt payload for a downstream generator."""

    zone_a_identity: str = ""
    zone_b_evidence: str = ""
    zone_c_episodic: str = ""
    rendered: str = ""
    token_estimate: int = 0
    entities: List[Dict[str, Any]] = field(default_factory=list)
    propositions: List[Dict[str, Any]] = field(default_factory=list)
    constraints: List[Dict[str, Any]] = field(default_factory=list)
    disputes: List[Dict[str, Any]] = field(default_factory=list)
    as_of_valid: Optional[float] = None
    as_of_tx: Optional[float] = None
    provenance: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "zone_a_identity": self.zone_a_identity,
            "zone_b_evidence": self.zone_b_evidence,
            "zone_c_episodic": self.zone_c_episodic,
            "rendered": self.rendered,
            "token_estimate": self.token_estimate,
            "entities": self.entities,
            "propositions": self.propositions,
            "constraints": self.constraints,
            "disputes": self.disputes,
            "as_of_valid": self.as_of_valid,
            "as_of_tx": self.as_of_tx,
            "provenance": self.provenance,
            "notes": self.notes,
        }

    def to_prompt(self) -> str:
        return self.rendered


@dataclass
class TurnResult:
    """Outcome of ingesting a single conversational turn."""

    turn_id: str
    text: str = ""
    speaker: str = ""
    entities: List[EntitySpan] = field(default_factory=list)
    propositions: List[Proposition] = field(default_factory=list)
    edges: List[Hyperedge] = field(default_factory=list)
    conflicts: List[Dict[str, Any]] = field(default_factory=list)
    acts: List[Dict[str, Any]] = field(default_factory=list)
    tx_time: float = 0.0
    valid_time: float = 0.0
    latency_ms: float = 0.0
    llm_tokens: int = 0
    notes: List[str] = field(default_factory=list)
    # Structured observability trace (stage timings, speech act, hygiene
    # rejections, state verdicts, safety pins, token ledger). Kept separate from
    # ``notes`` so it stays machine-readable.
    trace: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "text": self.text,
            "speaker": self.speaker,
            "entities": [e.to_dict() for e in self.entities],
            "propositions": [p.to_dict() for p in self.propositions],
            "edges": [e.to_dict() for e in self.edges],
            "conflicts": self.conflicts,
            "acts": self.acts,
            "tx_time": self.tx_time,
            "valid_time": self.valid_time,
            "latency_ms": round(self.latency_ms, 3),
            "llm_tokens": self.llm_tokens,
            "notes": self.notes,
            "trace": self.trace,
        }
