"""Reader LLM seam (temperature = 0) + a deterministic fallback reader.

The benchmark asks a *reader* to answer a question from a compiled MEMORY
block. Two implementations share one interface so a head-to-head run can use
the **exact same** reader for H-CRAB, Mem0 and Zep:

* :class:`LlmReader`      -- a real chat-completion call (OpenAI-compatible,
  ``temperature=0``), used whenever an API key is configured. Falls back across
  ``LLM_*`` / ``OPENAI_*`` / ``OPENROUTER_*`` env vars exactly like the app.
* :class:`ExtractiveReader` -- a dependency-free, deterministic *stub* reader.
  It is used only when no key is present (offline smoke runs) and is
  deliberately weak: it extracts the best-overlapping span from MEMORY and
  abstains when nothing overlaps. Reported scores under the stub are a *lower
  bound* on retrieval quality, not on reader quality.

The grounding system prompt is imported from the engine's chat session so the
reader sees the same contract the real product uses.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural_hcrab.hcrab_core.chat_session import build_prompt  # noqa: E402
from .http import post_json  # noqa: E402
from neural_hcrab.config.settings import estimate_token_count  # noqa: E402

ABSTAIN_TEXT = "I don't know."
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass
class ReaderOutput:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    abstained: bool = False
    reader: str = ""

    @property
    def external_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "abstained": self.abstained,
            "reader": self.reader,
        }


class MemoryReader:
    """Answer a question from a compiled MEMORY block."""

    name = "reader"

    def answer(self, question: str, memory: str) -> ReaderOutput:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- #
# deterministic offline stub
# --------------------------------------------------------------------------- #
def _tokens(text: str) -> List[str]:
    return [m.group(0).casefold() for m in _WORD_RE.finditer(text or "")]


class ExtractiveReader(MemoryReader):
    """Deterministic, dependency-free fallback reader.

    Parses the compiled MEMORY block for ``- SUBJ | PRED | OBJ`` triples and
    ``- turn ...: "..."`` episodic spans, scores each span by question overlap
    and returns the best one (or abstains when nothing overlaps).
    """

    name = "extractive-stub"

    def __init__(self, min_overlap: int = 1) -> None:
        self.min_overlap = int(min_overlap)

    @staticmethod
    def _strip_state(obj: str) -> str:
        return re.sub(r"\s*\(state=.*?\)\s*$", "", obj or "").strip()

    @classmethod
    def _candidates(cls, memory: str) -> List[Tuple[str, str]]:
        """Return ``(answer_text, context)`` candidate spans."""
        out: List[Tuple[str, str]] = []
        for line in (memory or "").splitlines():
            line = line.strip()
            if not line.startswith("- "):
                continue
            body = line[2:].strip()
            if body.startswith("turn "):
                m = re.search(r':\s*"(.*)"\s*$', body)
                if m and m.group(1).strip():
                    out.append((m.group(1).strip(), ""))
                continue
            if " | " in body:
                parts = body.split(" | ")
                if len(parts) >= 3:
                    subj = parts[0].strip()
                    pred = parts[1].strip()
                    obj = cls._strip_state(" | ".join(parts[2:]))
                    if obj.startswith("-"):
                        continue  # negated belief: not a positive answer
                    if obj:
                        out.append((obj, f"{subj} {pred}"))
                continue
        return out

    def answer(self, question: str, memory: str) -> ReaderOutput:
        candidates = self._candidates(memory)
        # Learn function-like tokens from the candidate pool itself: a token that
        # recurs across most candidates carries no discriminative content, so a
        # match on it alone is *casual lexical overlap*, not evidence. This mirrors
        # the engine's language-agnostic document-frequency statistic (no word
        # list) and lets the stub decline an unanswerable question instead of
        # latching onto a shared "when"/"did"/"the".
        function_like = self._function_like(candidates)
        q = {t for t in _tokens(question) if t not in function_like}
        best_text, best_score = "", 0.0
        for text, ctx in candidates:
            cand = {t for t in (_tokens(text) + _tokens(ctx)) if t not in function_like}
            if not q or not cand:
                continue
            overlap = len(q & cand)
            if not overlap:
                continue
            # Prefer spans that cover more of the question (Jaccard-ish).
            score = overlap / float(max(1, len(q)))
            if score > best_score:
                best_score, best_text = score, text
        prompt_tokens = estimate_token_count(build_prompt(memory, question))
        if best_score < self.min_overlap / float(max(1, len(q))) or not best_text:
            return ReaderOutput(text=ABSTAIN_TEXT, prompt_tokens=prompt_tokens,
                                completion_tokens=3, abstained=True, reader=self.name)
        completion = estimate_token_count(best_text)
        return ReaderOutput(text=best_text, prompt_tokens=prompt_tokens,
                            completion_tokens=completion, abstained=False, reader=self.name)

    @staticmethod
    def _function_like(candidates: List[Tuple[str, str]]) -> set:
        """Tokens that recur across most candidate spans (learned, no word list).

        Inert until there are enough candidates for a document-frequency ratio to
        mean anything (``n < 4``), so tiny fixtures behave exactly as before.
        """
        docs = [set(_tokens(t)) | set(_tokens(c)) for t, c in candidates]
        n = len(docs)
        if n < 4:
            return set()
        df: Dict[str, int] = {}
        for d in docs:
            for tok in d:
                df[tok] = df.get(tok, 0) + 1
        return {tok for tok, c in df.items() if c >= 3 and c >= 0.6 * n}


# --------------------------------------------------------------------------- #
# real LLM reader (OpenAI-compatible, temperature=0)
# --------------------------------------------------------------------------- #
def _env(*names: str) -> Optional[str]:
    for n in names:
        v = os.environ.get(n)
        if v and v.strip():
            return v.strip()
    return None


def reader_config_from_env() -> Optional[dict]:
    key = _env("LLM_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")
    if not key:
        return None
    provider = (_env("LLM_PROVIDER") or "").lower()
    if not provider:
        provider = "openrouter" if os.environ.get("OPENROUTER_API_KEY") else "openai"
    default_model = "openai/gpt-4o-mini" if provider == "openrouter" else "gpt-4o-mini"
    default_base = "https://openrouter.ai/api/v1" if provider == "openrouter" else "https://api.openai.com/v1"
    return {
        "api_key": key,
        "model": _env("LLM_MODEL") or default_model,
        "base_url": (_env("LLM_BASE_URL") or default_base).rstrip("/"),
        "timeout": int(_env("LLM_TIMEOUT_MS") or "60000") / 1000.0,
        "referer": _env("LLM_REFERER", "OPENROUTER_REFERER"),
        "title": _env("LLM_TITLE", "OPENROUTER_TITLE"),
    }


class LlmReader(MemoryReader):
    """OpenAI-compatible chat reader with ``temperature=0``."""

    def __init__(self, config: Optional[dict] = None) -> None:
        self.config = config or reader_config_from_env()
        if not self.config:
            raise RuntimeError("LlmReader requires an API key (LLM_API_KEY/OPENAI_API_KEY/OPENROUTER_API_KEY)")
        self.name = f"llm:{self.config['model']}"

    @staticmethod
    def available() -> bool:
        return reader_config_from_env() is not None

    def answer(self, question: str, memory: str) -> ReaderOutput:
        prompt = build_prompt(memory, question)
        headers = {"Content-Type": "application/json",
                   "Authorization": f"Bearer {self.config['api_key']}"}
        if self.config.get("referer"):
            headers["HTTP-Referer"] = self.config["referer"]
        if self.config.get("title"):
            headers["X-Title"] = self.config["title"]
        body = {
            "model": self.config["model"],
            "temperature": 0,
            "max_tokens": 256,
            "messages": [{"role": "user", "content": prompt}],
        }
        payload = post_json(f"{self.config['base_url']}/chat/completions", body, headers,
                            timeout=self.config["timeout"], label="reader provider")
        text = ""
        try:
            text = (payload.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
        except (AttributeError, IndexError, TypeError):  # pragma: no cover
            text = ""
        text = text.strip()
        usage = payload.get("usage") or {}
        if usage.get("total_tokens"):
            pt = int(usage.get("prompt_tokens", 0))
            ct = int(usage.get("completion_tokens", 0))
        else:
            pt = estimate_token_count(prompt)
            ct = estimate_token_count(text)
        abstained = (not text) or text.lower().strip(" .!").startswith("i don't know") \
            or text.lower().strip(" .!").startswith("i do not know")
        return ReaderOutput(text=text or ABSTAIN_TEXT, prompt_tokens=pt, completion_tokens=ct,
                            abstained=abstained, reader=self.name)


def build_reader(prefer_llm: bool = True) -> MemoryReader:
    """Return an :class:`LlmReader` when a key exists, else the stub reader."""
    if prefer_llm and LlmReader.available():
        try:
            return LlmReader()
        except RuntimeError:  # pragma: no cover - defensive
            pass
    return ExtractiveReader()


__all__ = ["ReaderOutput", "MemoryReader", "ExtractiveReader", "LlmReader",
           "build_reader", "reader_config_from_env", "ABSTAIN_TEXT"]
