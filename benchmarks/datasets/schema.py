"""Unified, benchmark-agnostic schemas.

Every loader normalises its raw dataset into the same small set of dataclasses
so the evaluation runner, reader and judge never need to know whether a
conversation came from LoCoMo or LongMemEval.

The one cross-cutting concept is a **normalised question category** drawn from
:data:`CATEGORIES`. Both source datasets ship their own integer / string
taxonomies; the loaders map them onto this shared vocabulary so per-category
scores are directly comparable across benchmarks and across systems.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------------- #
# Normalised categories (shared by every loader / system under test)
# --------------------------------------------------------------------------- #
#: Canonical evaluation categories.
CATEGORIES: tuple = (
    "single-hop",       # one fact stated in one session
    "multi-hop",        # combine facts across turns / sessions
    "temporal",         # time / ordering / duration reasoning
    "knowledge-update", # a later turn supersedes an earlier belief
    "open-domain",      # needs knowledge not present in the dialogue
    "adversarial",      # distractor / unanswerable / abstention expected
)

#: Categories whose expected behaviour is to *abstain* (no answer in memory).
ABSTENTION_CATEGORIES: frozenset = frozenset({"adversarial"})


@dataclass
class Turn:
    """A single conversational utterance."""

    speaker: str
    text: str
    session_id: str
    role: str = "user"            # "user" mutates beliefs, "assistant" is read-only
    timestamp: Optional[float] = None  # epoch seconds (UTC), for bitemporal ingest
    timestamp_raw: str = ""
    dia_id: str = ""              # LoCoMo dialogue id / LongMemEval turn index
    has_answer: bool = False      # LongMemEval marks evidence turns inline

    def to_dict(self) -> Dict[str, Any]:
        return {
            "speaker": self.speaker,
            "text": self.text,
            "session_id": self.session_id,
            "role": self.role,
            "timestamp": self.timestamp,
            "timestamp_raw": self.timestamp_raw,
            "dia_id": self.dia_id,
            "has_answer": self.has_answer,
        }


@dataclass
class Session:
    """A chronologically-ordered block of turns (one chat session)."""

    session_id: str
    timestamp: Optional[float]
    timestamp_raw: str
    turns: List[Turn] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "timestamp_raw": self.timestamp_raw,
            "turns": [t.to_dict() for t in self.turns],
        }


@dataclass
class Question:
    """A benchmark question with its ground truth and normalised category."""

    question_id: str
    question: str
    answer: str
    category: str
    evidence: List[str] = field(default_factory=list)  # dia_ids / session ids
    is_abstention: bool = False
    adversarial_answer: str = ""   # the plausible-but-wrong distractor, if any
    question_date: Optional[float] = None
    raw_category: Any = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def answerable(self) -> bool:
        """True when a definite gold answer exists in the memory."""
        return bool(self.answer) and not self.is_abstention

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "answer": self.answer,
            "category": self.category,
            "evidence": list(self.evidence),
            "is_abstention": self.is_abstention,
            "adversarial_answer": self.adversarial_answer,
            "question_date": self.question_date,
            "raw_category": self.raw_category,
        }


@dataclass
class Conversation:
    """One memory instance: an ordered set of sessions + its questions."""

    conversation_id: str
    sessions: List[Session] = field(default_factory=list)
    questions: List[Question] = field(default_factory=list)
    speakers: List[str] = field(default_factory=list)
    dataset: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_turns(self) -> int:
        return sum(len(s.turns) for s in self.sessions)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "dataset": self.dataset,
            "speakers": list(self.speakers),
            "n_sessions": len(self.sessions),
            "n_turns": self.n_turns,
            "sessions": [s.to_dict() for s in self.sessions],
            "questions": [q.to_dict() for q in self.questions],
            "meta": self.meta,
        }


__all__ = [
    "CATEGORIES",
    "ABSTENTION_CATEGORIES",
    "Turn",
    "Session",
    "Question",
    "Conversation",
]
