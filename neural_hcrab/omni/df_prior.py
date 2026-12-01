"""Cold-start document-frequency prior (data, not a word list).

The admission gate learns function words from the *local* corpus
(``df / doc_count``). That statistic is meaningless for the first few turns, so
``"The"`` / ``"What"`` / ``"In"`` slip through as entities. This module supplies a
*prior*: per-token general-corpus frequencies (Zipf scale) shipped as a data
file, ``models/df_prior.json``, built offline by ``scripts/build_df_prior.py``.

Invariants
----------
* The engine embeds **no** vocabulary. The file is a trained/derived artifact,
  exactly like ``cognitive_act_head.json``; delete it and the gate falls back to
  the purely local statistic.
* The prior is consulted **only while the local corpus is cold**
  (``doc_count < min_docs``). Once enough turns exist the local statistic takes
  over, so a domain term that is globally common never gets stripped for good.
* Known limit: the shipped prior has no romanised-Hinglish coverage (see
  ``scripts/build_df_prior.py``); build one from real chat data to cover it.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Dict, Optional


def _key(token: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", token or "").split()).casefold()


class DfPrior:
    """Token -> general-corpus Zipf frequency (higher == more function-like)."""

    def __init__(self, zipf: Optional[Dict[str, float]] = None, meta: Optional[dict] = None) -> None:
        self._zipf: Dict[str, float] = dict(zipf or {})
        self.meta: dict = dict(meta or {})

    def __len__(self) -> int:
        return len(self._zipf)

    def zipf(self, token: str) -> float:
        return float(self._zipf.get(_key(token), 0.0))

    def is_function_word(self, token: str, threshold: float) -> bool:
        return self.zipf(token) >= float(threshold)

    @classmethod
    def load(cls, path: str) -> Optional["DfPrior"]:
        """Load the prior; ``None`` when the file is absent or unreadable."""
        p = Path(path)
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            tokens = data.get("tokens") or {}
            return cls({_key(k): float(v) for k, v in tokens.items()},
                       meta={k: v for k, v in data.items() if k != "tokens"})
        except Exception:  # pragma: no cover - defensive: a bad file must not crash ingest
            return None
