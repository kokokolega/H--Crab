"""Graph hygiene -- a structural, corpus-statistics *admission gate*.

Before any entity / proposition is written into the bitemporal hypergraph it
must pass this gate. The gate answers one question: *"is this node
well-formed, content-bearing, and a legitimate current-state assertion?"*

Design invariant (shared with :mod:`neural_hcrab.hcrab_core.perception`):
**no language-specific word lists**. Function words are learned from the corpus
itself with the document-frequency statistic -- a token whose
``df / doc_count`` exceeds a threshold behaves like a stop word in *any*
language, so ``"the"`` (df ~= N) is rejected while a rare content token is kept.
Nothing here is a hand-written stop-word / pronoun / interrogative table.

The gate provides three services:

1. :meth:`AdmissionGate.normalize_key` -- NFKC + casefold + whitespace collapse
   so ``"The"``, ``"the"`` and ``"the "`` canonicalise to one key.
2. :meth:`AdmissionGate.admit_entity` -- rejects empty / punctuation-only /
   learned-function-word spans, returning a *cleaned* surface with leading and
   trailing function words stripped (``"the deployment region"`` ->
   ``"deployment region"``).
3. :meth:`AdmissionGate.admit_proposition` -- rejects propositions with no
   content subject or a predicate that is pure functional framing (*predicate
   bleed*), and classifies the speech act as assertive vs. non-assertive so a
   question can never be admitted as a current-state row.

A decision is recorded per candidate so the caller can emit structured
``hygiene_rejections`` into the request trace.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .df_prior import DfPrior

# Acts that never assert a current-state belief. Their propositions are stored
# as HYPOTHETICAL and must never reach ZONE A as a "current state" row.
NON_ASSERTIVE_ACTS: frozenset = frozenset(
    {"QUESTION", "REQUEST", "META", "HYPOTHESIZE", "DEFINE_CONSTRAINT"}
)

# Acts that explicitly amend a prior belief (supersede, not dispute).
CORRECTIVE_ACTS: frozenset = frozenset({"CORRECT", "RETRACT"})


# --------------------------------------------------------------------------- #
# Unicode helpers (categories only -- no lexical knowledge)
# --------------------------------------------------------------------------- #
def _is_content_char(ch: str) -> bool:
    """Letter or number (categories ``L*`` / ``N*``)."""
    return unicodedata.category(ch)[0] in ("L", "N")


def content_chars(surface: str) -> int:
    return sum(1 for ch in surface if _is_content_char(ch))


def non_space_chars(surface: str) -> int:
    return sum(1 for ch in surface if not ch.isspace())


def normalize_key(surface: str) -> str:
    """Canonical, case-folded key for an entity / predicate surface."""
    return " ".join(unicodedata.normalize("NFKC", surface or "").split()).casefold()


@dataclass
class HygieneDecision:
    """Outcome of an admission decision (JSON-serialisable)."""

    admitted: bool
    reason: str = "ok"
    cleaned: str = ""
    flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "admitted": self.admitted,
            "reason": self.reason,
            "cleaned": self.cleaned,
            "flags": list(self.flags),
        }


class AdmissionGate:
    """Structural admission gate for hypergraph nodes.

    Parameters
    ----------
    min_docs:
        Minimum corpus size (``doc_count``) before the learned function-word
        test is trusted. Below this the gate only enforces *structural*
        well-formedness, so a cold-start engine never rejects everything.
    function_word_df_ratio:
        A token is a (learned) function word when ``df / doc_count`` is at or
        above this ratio and the corpus is large enough.
    min_content_chars:
        Minimum number of letter/number characters a surface must carry.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        min_docs: int = 4,
        function_word_df_ratio: float = 0.60,
        fw_min_df: int = 3,
        min_content_chars: int = 1,
        max_function_word_frac: float = 0.99,
        symbol_ratio_floor: float = 0.34,
        prior: Optional[DfPrior] = None,
        prior_zipf_threshold: float = 6.0,
        prior_always: bool = False,
    ) -> None:
        self.enabled = bool(enabled)
        # Cold-start prior (data file). Only consulted while the local corpus is
        # smaller than ``min_docs``; afterwards the learned local df decides.
        self.prior = prior
        self.prior_zipf_threshold = float(prior_zipf_threshold)
        # When True the prior also reinforces the learned local statistic once the
        # corpus is warm (otherwise it only covers the cold start).
        self.prior_always = bool(prior_always)
        self.min_docs = int(min_docs)
        self.function_word_df_ratio = float(function_word_df_ratio)
        # Absolute document-frequency floor: a token must recur this often before
        # it can be a function word at all. Without it a tiny, repetitive corpus
        # would label a recurring *content* word ("deployment region") a function
        # word because it appears in every document.
        self.fw_min_df = int(fw_min_df)
        self.min_content_chars = int(min_content_chars)
        self.max_function_word_frac = float(max_function_word_frac)
        self.symbol_ratio_floor = float(symbol_ratio_floor)
        self._df_cache: Dict[str, int] = {}

    # -- learned function-word statistic ---------------------------------- #
    def _df(self, term: str, df_lookup: Optional[Callable[[str], int]]) -> int:
        if df_lookup is None:
            return 0
        hit = self._df_cache.get(term)
        if hit is not None:
            return hit
        try:
            val = int(df_lookup(term))
        except Exception:  # pragma: no cover - defensive
            val = 0
        self._df_cache[term] = val
        return val

    def function_word(
        self,
        term: str,
        df_lookup: Optional[Callable[[str], int]],
        doc_count: int,
    ) -> bool:
        """True when ``term`` behaves like a stop word for this corpus.

        Purely statistical: a token seen in (almost) every document carries no
        discriminative content. Recurring across a *large* corpus is the signal;
        a single cold-start utterance never triggers it.
        """
        if not term:
            return False
        prior_hit = bool(self.prior is not None
                         and self.prior.is_function_word(term, self.prior_zipf_threshold))
        if doc_count < self.min_docs:
            # Cold start: the local statistic is meaningless, use the prior alone.
            return prior_hit
        if prior_hit and self.prior_always:
            return True
        df = self._df(term, df_lookup)
        if df <= 0:
            return False
        # Absolute floor: a token must recur at least ``fw_min_df`` times across
        # the corpus before it can be a function word. In a tiny, repetitive
        # corpus every *content* token has df == doc_count, so the ratio alone
        # would mislabel it; the floor requires genuine recurrence.
        if df < self.fw_min_df:
            return False
        return (df / float(max(1, doc_count))) >= self.function_word_df_ratio

    def _tokens(self, surface: str) -> List[str]:
        return [w for w in normalize_key(surface).split() if w]

    def function_word_frac(
        self,
        surface: str,
        df_lookup: Optional[Callable[[str], int]],
        doc_count: int,
    ) -> float:
        toks = self._tokens(surface)
        if not toks:
            return 1.0
        fw = sum(1 for t in toks if self.function_word(t, df_lookup, doc_count))
        return fw / float(len(toks))

    def clean_surface(
        self,
        surface: str,
        df_lookup: Optional[Callable[[str], int]] = None,
        doc_count: int = 0,
    ) -> str:
        """Strip leading/trailing learned function words from a surface.

        The *original* casing of the surviving tokens is preserved -- only the
        decision ("is this token a learned function word?") is case-folded. This
        keeps display surfaces intact while normalising the stored *key* (via
        :func:`normalize_key` at the storage boundary).
        """
        toks = (surface or "").split()
        while toks and self.function_word(normalize_key(toks[0]), df_lookup, doc_count):
            toks.pop(0)
        while toks and self.function_word(normalize_key(toks[-1]), df_lookup, doc_count):
            toks.pop()
        return " ".join(toks)

    # -- subject repair ---------------------------------------------------- #
    def repair_subject(
        self,
        subject_surface: str,
        predicate_surface: str,
        df_lookup: Optional[Callable[[str], int]] = None,
        doc_count: int = 0,
    ) -> Tuple[str, str]:
        """Re-attach a leaked noun phrase when the subject is only function words.

        On the cold path the perception layer can emit ``The | deployment region
        is | Frankfurt``: the real subject NP leaked into the predicate and the
        subject slot holds a bare function word. Once the gate strips ``The`` the
        subject is empty and the whole turn would be rejected. Here the
        predicate's leading *content* tokens (up to its first function word) move
        back into the subject, giving ``The deployment region | is | Frankfurt``.
        Returns ``(subject, predicate)`` unchanged when the subject already has
        content or no safe split exists. Uses only the learned/prior function-word
        statistic -- no word list.
        """
        if not self.enabled or not (subject_surface or "").strip():
            return subject_surface, predicate_surface
        if self.clean_surface(subject_surface, df_lookup, doc_count):
            return subject_surface, predicate_surface
        toks = (predicate_surface or "").split()
        i = 0
        while i < len(toks) and not self.function_word(normalize_key(toks[i]), df_lookup, doc_count):
            i += 1
        if i == 0 or i >= len(toks):
            # predicate starts with a function word (nothing to move) or has no
            # function word at all (cannot tell where the noun phrase ends).
            return subject_surface, predicate_surface
        return f"{subject_surface} {' '.join(toks[:i])}".strip(), " ".join(toks[i:])

    # -- entity admission -------------------------------------------------- #
    def admit_entity(
        self,
        surface: str,
        *,
        df_lookup: Optional[Callable[[str], int]] = None,
        doc_count: int = 0,
    ) -> HygieneDecision:
        raw = (surface or "").strip()
        if not raw:
            return HygieneDecision(False, "empty")
        if content_chars(raw) < self.min_content_chars:
            return HygieneDecision(False, "no_content_chars")
        ns = non_space_chars(raw)
        if ns and (content_chars(raw) / float(ns)) < self.symbol_ratio_floor:
            return HygieneDecision(False, "symbol_dominated", cleaned=raw)
        if not self.enabled:
            return HygieneDecision(True, "ok", cleaned=raw)
        cleaned = self.clean_surface(raw, df_lookup, doc_count)
        if not cleaned:
            return HygieneDecision(False, "function_word_only", cleaned="")
        frac = self.function_word_frac(cleaned, df_lookup, doc_count)
        if frac >= self.max_function_word_frac:
            return HygieneDecision(False, "function_word_only", cleaned=cleaned,
                                   flags=["function_word"])
        return HygieneDecision(True, "ok", cleaned=cleaned)

    # -- proposition admission -------------------------------------------- #
    def admit_proposition(
        self,
        *,
        subject_surface: str,
        predicate_surface: str,
        object_surface: Optional[str] = None,
        act: str = "ASSERT",
        df_lookup: Optional[Callable[[str], int]] = None,
        doc_count: int = 0,
        keep_subject: bool = False,
    ) -> HygieneDecision:
        """Validate a candidate ``(s, p, o)`` before it is persisted.

        ``keep_subject`` skips function-word stripping of the subject; the engine
        sets it for the cold-start fallback where the subject ("I") was already
        deliberately kept.
        """
        flags: List[str] = []
        subj_clean = (subject_surface or "").strip() if keep_subject else \
            self.clean_surface(subject_surface, df_lookup, doc_count)
        if content_chars(subj_clean) < self.min_content_chars:
            return HygieneDecision(False, "no_content_subject", cleaned=subj_clean)

        assertive = act not in NON_ASSERTIVE_ACTS
        if not assertive:
            flags.append("non_assertive")

        # A proposition needs *some* content: an empty predicate with no object
        # carries no relation at all. A predicate that merely repeats the subject
        # is bleed, not a relation. (A bare copula / preposition such as "is" or
        # "in" is a perfectly valid relation and is *not* rejected -- "predicate
        # bleed" is specifically the subject's content leaking into the predicate.)
        pred_toks = self._tokens(predicate_surface)
        obj_clean = self.clean_surface(object_surface or "", df_lookup, doc_count) if object_surface else ""
        if not pred_toks:
            # No relation at all, with or without an object: ``Wow | '' | Caroline`` is
            # an interjection, not a fact. (It also minted an empty-surface predicate
            # that rendered as a raw ``pred_<hash>`` id in the packet.)
            return HygieneDecision(False, "no_relation", cleaned=subj_clean, flags=flags)
        subj_toks = self._tokens(subj_clean)
        if pred_toks and subj_toks and pred_toks == subj_toks:
            return HygieneDecision(False, "predicate_bleed", cleaned=subj_clean,
                                   flags=flags + ["predicate_bleed"])
        return HygieneDecision(True, "ok", cleaned=subj_clean, flags=flags)

    # -- utility ----------------------------------------------------------- #
    def classify_act(self, act: str) -> Dict[str, bool]:
        return {
            "assertive": act not in NON_ASSERTIVE_ACTS,
            "corrective": act in CORRECTIVE_ACTS,
            "question": act == "QUESTION",
        }


# --------------------------------------------------------------------------- #
# Safety pinning (decay-exempt critical facts)
# --------------------------------------------------------------------------- #
class SafetyTagger:
    """Tags safety-critical facts so they are never decayed / evicted.

    Detection is **data-driven, never an inline word list**: the tagger consults
    (a) an explicit caller hint, (b) a persisted *safety lexicon* that is learned
    / taught at runtime (``online_feedback({"op": "pin_safety", "term": ...})``)
    and shipped as data (``models/safety_lexicon.json``), and (c) structural
    signals (a declared constraint, or a negated instruction).

    The lexicon is deliberately empty by default so the module embeds no
    language-specific vocabulary; callers teach it the terms that matter for
    their deployment (e.g. allergens, hard prohibitions).
    """

    def __init__(self, *, enabled: bool = True, lexicon: Optional[Sequence[str]] = None) -> None:
        self.enabled = bool(enabled)
        self._terms: set = set()
        for t in lexicon or ():
            self.teach(t)

    def teach(self, term: str) -> None:
        key = normalize_key(term)
        if key:
            self._terms.add(key)

    def forget(self, term: str) -> None:
        self._terms.discard(normalize_key(term))

    def lexicon(self) -> List[str]:
        return sorted(self._terms)

    def to_dict(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "terms": self.lexicon()}

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SafetyTagger":
        data = data or {}
        return cls(enabled=bool(data.get("enabled", True)), lexicon=list(data.get("terms", []) or []))

    def matches_lexicon(self, *surfaces: str) -> bool:
        if not self.enabled or not self._terms:
            return False
        for s in surfaces:
            toks = set(normalize_key(s or "").split())
            if toks & self._terms:
                return True
        return False

    def classify(
        self,
        *,
        hint: Optional[bool] = None,
        act: str = "ASSERT",
        subject: str = "",
        predicate: str = "",
        object_: str = "",
    ) -> bool:
        """Return True when the fact must be safety-pinned."""
        if not self.enabled:
            return bool(hint)
        if hint:
            return True
        if act == "DEFINE_CONSTRAINT":
            return True
        return self.matches_lexicon(subject, predicate, object_)


# --------------------------------------------------------------------------- #
# Correction-intent detection (structural, no word lists)
# --------------------------------------------------------------------------- #
# A *direct self-correction* amends a belief the user previously stated; a
# *conflicting multi-source claim* must keep both versions (DISPUTED). The
# engine distinguishes them by (a) the learned speech act (``CORRECT``) and
# (b) a purely structural "meta-clause" marker: a short leading clause closed by
# a clause-boundary punctuation and followed by a full clause. The second form
# is what ``"Please correct: the region is Frankfurt."`` looks like. No lexicon
# is consulted -- only the presence/position of clause punctuation.
def _strong_boundary_codepoints() -> frozenset:
    # Colon / semicolon / dash: a strong "meta prefix" marker in any script.
    return frozenset({":", ";", "\uff1a", "\uff1b", "\u2014", "\u2013"})


def _weak_boundary_codepoints() -> frozenset:
    # Comma: a weaker marker, accepted only for a very short prefix so a plain
    # appositive clause does not get mistaken for a self-correction.
    return frozenset({",", "\uff0c"})


def _content_token_count(surface: str) -> int:
    return len([w for w in (surface or "").split() if any(_is_content_char(c) for c in w)])


def split_correction(text: str, act: str) -> Tuple[bool, str]:
    """Return ``(is_correction, substance)`` for an utterance.

    ``substance`` is the *substantive* clause a correction asserts -- for a
    ``"Please correct: <clause>"`` utterance it is ``<clause>``, so extraction
    can run on the amendment alone. For an act-based correction (the learned
    head already said ``CORRECT``) the whole text is the substance.

    Recognition is purely *structural* -- the position of a clause-boundary
    punctuation and the length of the meta prefix (in tokens). No lexical list
    ("actually", "correction", ...) is consulted, so this works in any language.
    """
    raw = (text or "").strip()
    if not raw:
        return False, raw
    # The structural meta-prefix split runs *first*, even when the learned head
    # already says CORRECT. Otherwise an act-based correction short-circuits and
    # the meta prefix ("Please correct: ...") is never stripped, so the prefix
    # leaks into the proposition as its subject (``Please | correct ... | X``).
    structural, tail = structural_split(raw)
    if structural:
        return True, tail
    if act in CORRECTIVE_ACTS:
        return True, raw
    return False, raw


def structural_split(raw: str) -> Tuple[bool, str]:
    """Return ``(True, tail)`` when ``raw`` opens with a short meta prefix."""
    strong = _strong_boundary_codepoints()
    weak = _weak_boundary_codepoints()
    for i, ch in enumerate(raw):
        if ch not in strong and ch not in weak:
            continue
        head = raw[:i].strip()
        tail = raw[i + 1 :].strip()
        if content_chars(tail) < 2:
            break
        n_head = _content_token_count(head)
        # A meta prefix is a *short* opener ("Please correct", "Correction",
        # "Actually"); a comma-delimited opener must be even shorter.
        limit = 3 if ch in weak else 4
        if 0 < n_head <= limit:
            return True, tail
        break
    return False, raw


def detect_correction_intent(text: str, act: str) -> bool:
    """True when the utterance proposes to amend a prior belief directly."""
    return split_correction(text, act)[0]


__all__ = [
    "AdmissionGate",
    "HygieneDecision",
    "SafetyTagger",
    "NON_ASSERTIVE_ACTS",
    "CORRECTIVE_ACTS",
    "detect_correction_intent",
    "split_correction",
    "structural_split",
    "normalize_key",
    "content_chars",
]
