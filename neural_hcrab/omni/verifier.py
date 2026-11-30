"""Post-generation claim verifier.

After the downstream generator produces an answer, the verifier decomposes it
into atomic claims and checks each one against the *retrieved memory evidence*
using :mod:`neural_hcrab.omni.claim_support` (quote/span matching, arithmetic
consistency, AST/structural checks). The result is a JSON-serialisable report
that callers surface in the response metadata so unsupported claims can be
flagged -- or guarded -- before final delivery.

The verifier is deliberately **conservative**: a claim is flagged only when it
is *positively contradicted* (bad arithmetic, malformed structure) or has *no
overlap* with any evidence passage. It never invents support, and it never
consults a word list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .claim_support import SupportResult, check_claim, word_runs

# Sentence terminators across scripts (code points only).
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?\u3002\uff01\uff1f\u061f\u0964\u2026\n])\s+")
_BULLET_RE = re.compile(r"^\s*(?:[-*\u2022\u2023\u2043]|\d+[.)])\s+")
_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


@dataclass
class VerificationReport:
    """Outcome of verifying one generated answer."""

    status: str = "ok"  # ok | flagged
    supported: int = 0
    unsupported: int = 0
    total: int = 0
    flags: List[str] = field(default_factory=list)
    claims: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "supported": self.supported,
            "unsupported": self.unsupported,
            "total": self.total,
            "flags": list(self.flags),
            "claims": self.claims,
        }


class ClaimVerifier:
    """Verify generated claims against retrieved evidence."""

    def __init__(self, *, threshold: float = 0.55, enabled: bool = True,
                 max_claims: int = 40) -> None:
        self.threshold = float(threshold)
        self.enabled = bool(enabled)
        self.max_claims = int(max_claims)

    # ---------------------------------------------------------------- #
    @staticmethod
    def evidence_texts(packet: Any) -> List[str]:
        """Collect evidence passages from a ContextPacket (dict or object)."""
        if packet is None:
            return []
        if hasattr(packet, "to_dict"):
            data = packet.to_dict()
        elif isinstance(packet, dict):
            data = packet
        else:
            return []
        out: List[str] = []
        for key in ("zone_a_identity", "zone_b_evidence", "zone_c_episodic", "rendered"):
            block = data.get(key)
            if block:
                out.append(str(block))
        # individual proposition rows are strong evidence too
        for prop in data.get("propositions", []) or []:
            try:
                out.append(
                    "{subj} | {pred} | {obj}".format(
                        subj=prop.get("subject_id", ""),
                        pred=prop.get("predicate_surface", ""),
                        obj=prop.get("object_id") or prop.get("object_literal") or "",
                    )
                )
            except AttributeError:  # pragma: no cover - defensive
                continue
        return [t for t in out if t and t.strip()]

    def split_claims(self, answer: str) -> List[str]:
        text = (answer or "").strip()
        if not text:
            return []
        # keep fenced code blocks as their own claim (structural check target)
        claims: List[str] = []
        for block in _FENCE_RE.findall(text):
            if block.strip():
                claims.append(block.strip())
        text = _FENCE_RE.sub(" ", text)
        for raw in _SENT_SPLIT_RE.split(text):
            line = _BULLET_RE.sub("", raw).strip()
            if line:
                claims.append(line)
        return claims[: self.max_claims]

    # ---------------------------------------------------------------- #
    def verify(self, answer: str, evidence_texts: Sequence[str]) -> VerificationReport:
        if not self.enabled:
            return VerificationReport(status="ok")
        claims = self.split_claims(answer)
        if not claims:
            return VerificationReport(status="ok")
        results: List[Dict[str, Any]] = []
        supported = unsupported = 0
        for c in claims:
            res: SupportResult = check_claim(c, evidence_texts, threshold=self.threshold)
            row = {"claim": c, **res.to_dict()}
            results.append(row)
            if res.supported:
                supported += 1
            else:
                unsupported += 1
        flags: List[str] = []
        if unsupported:
            flags.append("unsupported_claims")
        return VerificationReport(
            status="flagged" if unsupported else "ok",
            supported=supported,
            unsupported=unsupported,
            total=len(claims),
            flags=flags,
            claims=results,
        )

    # ---------------------------------------------------------------- #
    def guard(self, answer: str, report: VerificationReport) -> str:
        """Return the answer, annotated when it carries unsupported claims."""
        if report.status == "ok" or not report.unsupported:
            return answer
        note = (
            "\n\n[verification] I could not ground every statement above in MEMORY; "
            f"{report.unsupported}/{report.total} claim(s) were unsupported."
        )
        return (answer or "") + note


__all__ = ["ClaimVerifier", "VerificationReport", "word_runs"]
