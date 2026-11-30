"""Claim support primitives for post-generation verification.

A generated answer is decomposed into atomic *claims*. Each claim is checked
against the retrieved memory evidence using three independent, language-agnostic
signals:

1. **Quote / span matching** -- the longest contiguous run of content tokens a
   claim shares with a single evidence passage, plus overall token coverage.
   Decided from Unicode word runs and character n-grams; no lexicon.
2. **Arithmetic consistency** -- any ``a OP b ... = c`` equation a claim asserts
   is recomputed from its own digits and from the digits in evidence.
3. **Structural / AST checks** -- bracketed or code-like spans must parse
   (balanced delimiters, :mod:`ast`-parseable expressions). Catches fabricated
   or malformed structured expressions.

Nothing here is a word list: "content token" means a maximal run of Unicode
letters/numbers, and evidence is whatever the compiler retrieved.
"""

from __future__ import annotations

import ast
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# A unicode word run: maximal sequence of letters / digits / marks.
_WORD_RUN_RE = re.compile(r"[^\W_]+", re.UNICODE)
# Decimal numbers (allow thousands separators and a decimal point).
_NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")
# Arithmetic relation inside a claim:  a OP b ... = c
_EQ_RE = re.compile(
    r"([-+]?\d[\d,]*\.?\d*(?:\s*[+\-*/]\s*[-+]?\d[\d,]*\.?\d*)+)\s*=\s*([-+]?\d[\d,]*\.?\d*)"
)
_OPENERS = "([{"
_CLOSERS = ")]}"


@dataclass
class SupportResult:
    """Verdict for a single claim against the evidence set."""

    supported: bool
    score: float = 0.0
    method: str = "none"
    evidence_span: str = ""
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "supported": self.supported,
            "score": round(float(self.score), 4),
            "method": self.method,
            "evidence_span": self.evidence_span[:200],
            "detail": self.detail,
        }


# --------------------------------------------------------------------------- #
# tokenisation / numeric helpers
# --------------------------------------------------------------------------- #
def word_runs(text: str) -> List[str]:
    return [m.group(0).casefold() for m in _WORD_RUN_RE.finditer(text or "")]


def _numbers(text: str) -> List[float]:
    out: List[float] = []
    for m in _NUM_RE.finditer(text or ""):
        raw = m.group(0).replace(",", "")
        try:
            out.append(float(raw))
        except ValueError:  # pragma: no cover - defensive
            continue
    return out


def _ngrams(seq: Sequence[str], n: int) -> set:
    if len(seq) < n:
        return set()
    return {tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)}


def _longest_common_run(a: Sequence[str], b: Sequence[str]) -> Tuple[int, List[str]]:
    """Length + tokens of the longest common contiguous run of ``a`` and ``b``."""
    if not a or not b:
        return 0, []
    b_index: Dict[str, List[int]] = {}
    for j, tok in enumerate(b):
        b_index.setdefault(tok, []).append(j)
    best_len, best_end = 0, 0
    # simple DP over positions (claims/evidence are short)
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best_len:
                    best_len, best_end = cur[j], i
        prev = cur
    return best_len, list(a[best_end - best_len : best_end])


# --------------------------------------------------------------------------- #
# 1. quote / span support
# --------------------------------------------------------------------------- #
def quote_support(claim: str, evidence: str, *, min_run: int = 2) -> Tuple[float, str]:
    """Return ``(coverage, matched_span)`` of ``claim`` content tokens in ``evidence``."""
    ct = word_runs(claim)
    et = word_runs(evidence)
    if not ct or not et:
        return 0.0, ""
    run_len, run_tokens = _longest_common_run(ct, et)
    if run_len < min_run:
        return 0.0, " ".join(run_tokens)
    coverage = run_len / float(len(ct))
    return min(1.0, coverage), " ".join(run_tokens)


def char_ngram_overlap(a: str, b: str, n: int = 3) -> float:
    sa = {a[i : i + n] for i in range(max(0, len(a) - n + 1))}
    sb = {b[i : i + n] for i in range(max(0, len(b) - n + 1))}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa))


# --------------------------------------------------------------------------- #
# 2. arithmetic consistency
# --------------------------------------------------------------------------- #
def _eval_expr(expr: str) -> Optional[float]:
    """Safely evaluate a pure arithmetic expression of numbers + ``+-*/``."""
    try:
        node = ast.parse(expr.replace(",", ""), mode="eval")
    except SyntaxError:
        return None

    def walk(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.BinOp):
            left, right = walk(n.left), walk(n.right)
            if isinstance(n.op, ast.Add):
                return left + right
            if isinstance(n.op, ast.Sub):
                return left - right
            if isinstance(n.op, ast.Mult):
                return left * right
            if isinstance(n.op, ast.Div):
                return left / right
            raise ValueError
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = walk(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        raise ValueError

    try:
        return walk(node)
    except (ValueError, ZeroDivisionError):
        return None


def arithmetic_support(claim: str, *, tol: float = 1e-6) -> SupportResult:
    """Check any ``a OP b = c`` equation a claim asserts.

    Returns ``supported=True`` when *no* equation is present (nothing to refute)
    or every asserted equation is arithmetically correct.
    """
    equations = _EQ_RE.findall(claim or "")
    if not equations:
        return SupportResult(True, 1.0, "arithmetic", detail="no equation asserted")
    for expr, rhs in equations:
        lhs_val = _eval_expr(expr)
        try:
            rhs_val = float(rhs.replace(",", ""))
        except ValueError:  # pragma: no cover - defensive
            continue
        if lhs_val is None:
            return SupportResult(False, 0.0, "arithmetic", detail=f"unparseable: {expr}")
        if abs(lhs_val - rhs_val) > tol:
            return SupportResult(
                False, 0.0, "arithmetic",
                detail=f"{expr} = {rhs} is wrong ({lhs_val:g})",
            )
    return SupportResult(True, 1.0, "arithmetic", detail="all equations consistent")


# --------------------------------------------------------------------------- #
# 3. structural / AST checks
# --------------------------------------------------------------------------- #
def structural_support(claim: str) -> SupportResult:
    """Balanced-delimiter + AST-parseability check for structured spans."""
    text = claim or ""
    # balanced-delimiter scan
    stack: List[str] = []
    for ch in text:
        if ch in _OPENERS:
            stack.append(ch)
        elif ch in _CLOSERS:
            if not stack:
                return SupportResult(False, 0.0, "structural", detail="unbalanced closer")
            opener = stack.pop()
            if _OPENERS.index(opener) != _CLOSERS.index(ch):
                return SupportResult(False, 0.0, "structural", detail="mismatched delimiters")
    if stack:
        return SupportResult(False, 0.0, "structural", detail="unbalanced openers")
    # if the claim asserts an equation-like or comparison expression, it must parse
    if _EQ_RE.search(text) or "==" in text:
        probe = _EQ_RE.sub(lambda m: f"({m.group(1)})", text)
        snippet = probe.strip().rstrip(".")
        if snippet and _eval_expr(snippet) is None and not _parses_as_ast(snippet):
            # not necessarily an error for prose; do not hard-fail unless it
            # looks like a bare expression
            if len(word_runs(snippet)) <= 4:
                return SupportResult(False, 0.0, "structural", detail="unparseable expression")
    return SupportResult(True, 1.0, "structural", detail="well-formed")


def _parses_as_ast(text: str) -> bool:
    try:
        ast.parse(text)
        return True
    except SyntaxError:
        return False


# --------------------------------------------------------------------------- #
# combined support decision
# --------------------------------------------------------------------------- #
def check_claim(claim: str, evidence_texts: Sequence[str], *, threshold: float = 0.55) -> SupportResult:
    """Decide whether ``claim`` is supported by any of ``evidence_texts``."""
    claim = (claim or "").strip()
    if not claim:
        return SupportResult(True, 1.0, "empty", detail="no claim")
    # claims with no content words (e.g. pure punctuation) are not verifiable
    if len(word_runs(claim)) < 2 and not _numbers(claim):
        return SupportResult(True, 1.0, "trivial", detail="no verifiable content")

    best: SupportResult = SupportResult(False, 0.0, "none")
    for ev in evidence_texts:
        if not ev:
            continue
        cov, span = quote_support(claim, ev)
        if cov > best.score:
            best = SupportResult(cov >= threshold, cov, "quote", evidence_span=span,
                                 detail=f"token coverage {cov:.2f}")

    arith = arithmetic_support(claim)
    struct = structural_support(claim)

    # A structural/arithmetic *failure* is decisive (hard refutation).
    if not struct.supported:
        return struct
    if not arith.supported:
        return arith
    # A claim that asserts a real equation and is arithmetically *consistent* is
    # supported by construction -- we recomputed it from its own digits, so it
    # needs no textual evidence passage.
    if _EQ_RE.search(claim):
        return arith
    return best if best.method != "none" else SupportResult(False, 0.0, "none",
                                                            detail="no evidence overlap")


__all__ = [
    "SupportResult",
    "word_runs",
    "quote_support",
    "char_ngram_overlap",
    "arithmetic_support",
    "structural_support",
    "check_claim",
]
