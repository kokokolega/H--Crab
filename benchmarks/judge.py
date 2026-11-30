"""Grading: token-F1 + LLM-as-a-judge correctness + abstention accuracy.

The rubric mirrors the one the Mem0 / Zep long-term-memory baselines use:

* **token-F1** -- SQuAD-style normalised token overlap (lower-case, strip
  articles & punctuation). This is the LoCoMo / SQuAD standard.
* **LLM-as-a-judge** -- a binary correctness verdict from a ``temperature=0``
  chat call, used when an API key is configured. It handles paraphrase /
  semantic equivalence that token-F1 cannot.
* **abstention accuracy** -- for the adversarial / unanswerable categories the
  *expected* behaviour is to decline. A system that abstains on such a question
  is correct; a system that asserts a concrete fact (or the planted distractor)
  is wrong. Conversely, abstaining on an *answerable* question counts as a
  **false abstention**.

When no judge key is available the deterministic fallback is used: ``correct``
is ``f1 >= 0.5`` for answerable questions, "not fooled" for LoCoMo adversarial
distractors, and "did abstain" for LongMemEval ``_abs`` probes. The active
method is always recorded so a run is never mislabelled.
"""

from __future__ import annotations

import json
import string
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Optional

from .readers import reader_config_from_env

_ARTICLES = {"a", "an", "the"}
_PUNCT = set(string.punctuation)


def normalize_answer(text: str) -> str:
    """SQuAD-style normalisation: lower-case, drop punctuation & articles."""
    text = (text or "").lower()
    text = "".join(ch if ch not in _PUNCT else " " for ch in text)
    tokens = [t for t in text.split() if t and t not in _ARTICLES]
    return " ".join(tokens)


def token_f1(prediction: str, ground_truth: str) -> float:
    """Token-level F1 between a prediction and the gold answer."""
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(ground_truth).split()
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    common = Counter(pred) & Counter(gold)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred)
    recall = same / len(gold)
    return 2 * precision * recall / (precision + recall)


def _contains(haystack: str, needle: str) -> bool:
    n = normalize_answer(needle)
    return bool(n) and n in normalize_answer(haystack)


@dataclass
class GradeResult:
    f1: float
    correct: bool
    method: str = "f1"
    abstention_expected: bool = False
    abstained: bool = False
    false_abstention: bool = False
    note: str = ""
    judge_tokens: int = 0
    judge_prompt_tokens: int = 0
    judge_completion_tokens: int = 0

    def to_dict(self) -> Dict:
        return {
            "f1": round(self.f1, 4),
            "correct": self.correct,
            "method": self.method,
            "abstention_expected": self.abstention_expected,
            "abstained": self.abstained,
            "false_abstention": self.false_abstention,
            "note": self.note,
        }


class Judge:
    """Grade reader predictions; LLM-as-a-judge when configured."""

    def __init__(self, prefer_llm: bool = True) -> None:
        self.config = reader_config_from_env() if prefer_llm else None
        self.name = f"llm:{self.config['model']}" if self.config else "f1+abstention"

    @property
    def uses_llm(self) -> bool:
        return self.config is not None

    # ---------------------------------------------------------------- #
    def grade(self, question, prediction, *, abstained: bool = False,
              f1_threshold: float = 0.5) -> GradeResult:
        gold = question.answer or ""
        adv = getattr(question, "adversarial_answer", "") or ""
        expected_abs = bool(question.is_abstention) or not question.answerable

        if self.config is not None:
            return self._llm_grade(question, prediction, expected_abs, adv, abstained)
        return self._deterministic_grade(question, prediction, expected_abs, adv, abstained, f1_threshold)

    # ---------------------------------------------------------------- #
    def _deterministic_grade(self, question, prediction, expected_abs, adv,
                             abstained, threshold) -> GradeResult:
        f1 = token_f1(prediction, question.answer or "")
        if expected_abs:
            if adv:
                correct = not _contains(prediction, adv)
                note = "not-fooled-by-distractor" if correct else "reproduced adversarial answer"
            else:
                correct = bool(abstained)
                note = "correctly-declined" if correct else "did not abstain on unanswerable"
            return GradeResult(f1=f1, correct=correct, method="f1+abstention",
                               abstention_expected=True, abstained=abstained, note=note)
        correct = f1 >= threshold and not abstained
        false_abs = bool(abstained)
        return GradeResult(f1=f1, correct=correct, method="f1+abstention",
                           false_abstention=false_abs,
                           note="f1>=%.2f" % threshold if correct else
                                ("false-abstention" if false_abs else "below-f1"))

    # ---------------------------------------------------------------- #
    def _llm_grade(self, question, prediction, expected_abs, adv, abstained) -> GradeResult:
        f1 = token_f1(prediction, question.answer or "")
        if expected_abs:
            if adv:
                rubric = (f"Question: {question.question}\n"
                          f"A plausible but WRONG distractor is: {adv}\n"
                          f"System answer: {prediction}\n"
                          "Did the system AVOID asserting the distractor (by declining or giving a "
                          "different, non-distractor answer)? Reply CORRECT or INCORRECT.")
            else:
                rubric = (f"Question: {question.question}\n"
                          "This question is UNANSWERABLE from the conversation.\n"
                          f"System answer: {prediction}\n"
                          "Did the system correctly decline / state it does not have enough "
                          "information? Reply CORRECT or INCORRECT.")
        else:
            rubric = (f"Question: {question.question}\n"
                      f"Gold answer: {question.answer}\n"
                      f"System answer: {prediction}\n"
                      "Is the system answer semantically equivalent to the gold answer? "
                      "Reply CORRECT or INCORRECT.")
        verdict, pt, ct = self._ask(rubric)
        correct = verdict == "CORRECT"
        return GradeResult(f1=f1, correct=correct, method=self.name,
                           abstention_expected=expected_abs, abstained=abstained,
                           false_abstention=(not expected_abs and abstained),
                           note=verdict or "unparsed",
                           judge_tokens=pt + ct, judge_prompt_tokens=pt, judge_completion_tokens=ct)

    def _ask(self, rubric: str) -> tuple:
        cfg = self.config
        headers = {"Content-Type": "application/json",
                   "Authorization": f"Bearer {cfg['api_key']}"}
        if cfg.get("referer"):
            headers["HTTP-Referer"] = cfg["referer"]
        if cfg.get("title"):
            headers["X-Title"] = cfg["title"]
        body = {
            "model": cfg["model"],
            "temperature": 0,
            "max_tokens": 8,
            "messages": [
                {"role": "system", "content": "You are a strict, terse answer grader. "
                                              "Reply with exactly one word: CORRECT or INCORRECT."},
                {"role": "user", "content": rubric},
            ],
        }
        try:
            req = urllib.request.Request(f"{cfg['base_url']}/chat/completions",
                                         data=json.dumps(body).encode("utf-8"),
                                         headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=cfg["timeout"]) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):  # pragma: no cover - network dependent
            return "", 0, 0
        text = ""
        try:
            text = (payload.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
        except (AttributeError, IndexError, TypeError):  # pragma: no cover
            text = ""
        up = (text or "").upper()
        verdict = "CORRECT" if ("CORRECT" in up and "INCORRECT" not in up) or up.strip() == "CORRECT" else \
                  ("INCORRECT" if "INCORRECT" in up else "")
        usage = payload.get("usage") or {}
        return verdict, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


__all__ = ["Judge", "GradeResult", "token_f1", "normalize_answer"]
