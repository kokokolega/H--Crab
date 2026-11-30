"""LongMemEval loader (``longmemeval_s`` / ``longmemeval_oracle`` / ``longmemeval_m``).

LongMemEval ships a list of items; each item is *its own* memory instance -- a
"haystack" of dated chat sessions plus a single probing question::

    {
      "question_id": "gpt4_2655b836",
      "question_type": "temporal-reasoning",
      "question": "...", "answer": "...",
      "question_date": "2023/04/10 (Mon) 23:07",
      "haystack_dates":   ["2023/04/10 (Mon) 17:50", ...],
      "haystack_session_ids": ["answer_4be1b6b4_2", ...],
      "haystack_sessions": [[{"role": "user", "content": "...", "has_answer": true}, ...], ...],
      "answer_session_ids": ["answer_4be1b6b4_2", ...]
    }

Three splits:

* ``longmemeval_oracle``  -- only the evidence sessions (tiny, fast, 500 items).
* ``longmemeval_s``       -- the full small haystack with distractors (~500 sessions/item).
* ``longmemeval_m``       -- the full medium haystack (very large, ~2.7 GB).

Question types map onto the shared vocabulary; question ids ending in ``_abs``
are the **abstention** probes (the haystack deliberately does *not* contain the
answer) and become the ``adversarial`` category.
"""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List, Optional

from ._io import load_json_cached, parse_longmemeval_datetime
from .schema import Conversation, Question, Session, Turn

DATASET = "longmemeval"

#: split name -> (local filename, [download urls], approx size note)
SPLITS: Dict[str, Dict[str, Any]] = {
    "longmemeval_oracle": {
        "filename": "longmemeval_oracle.json",
        "urls": ["https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/main/longmemeval_oracle"],
        "note": "evidence sessions only (~15 MB)",
    },
    "longmemeval_s": {
        "filename": "longmemeval_s.json",
        "urls": ["https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/main/longmemeval_s"],
        "note": "small full haystack (~278 MB)",
    },
    "longmemeval_m": {
        "filename": "longmemeval_m.json",
        "urls": ["https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/main/longmemeval_m"],
        "note": "medium full haystack (~2.7 GB)",
    },
}

#: LongMemEval ``question_type`` -> normalised category.
CATEGORY_MAP: Dict[str, str] = {
    "single-session-user": "single-hop",
    "single-session-assistant": "single-hop",
    "single-session-preference": "single-hop",
    "multi-session": "multi-hop",
    "temporal-reasoning": "temporal",
    "knowledge-update": "knowledge-update",
}


def _coerce_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if content is None:
        return ""
    try:
        return json.dumps(content, ensure_ascii=False)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return str(content)


def _build_conversation(item: Dict[str, Any]) -> Conversation:
    qid = str(item.get("question_id", "lme"))
    session_ids: List[str] = [str(s) for s in (item.get("haystack_session_ids") or [])]
    dates: List[str] = [str(d) for d in (item.get("haystack_dates") or [])]
    raw_sessions: List[Any] = list(item.get("haystack_sessions") or [])

    sessions: List[Session] = []
    for i, msgs in enumerate(raw_sessions):
        sid = session_ids[i] if i < len(session_ids) else f"{qid}:session_{i}"
        ts_raw = dates[i] if i < len(dates) else ""
        ts = parse_longmemeval_datetime(ts_raw)
        st = Session(session_id=sid, timestamp=ts, timestamp_raw=ts_raw)
        for j, m in enumerate(msgs or []):
            if not isinstance(m, dict):
                continue
            text = _coerce_content(m.get("content"))
            if not text:
                continue
            role = str(m.get("role", "user")).lower()
            role = "assistant" if role == "assistant" else "user"
            st.turns.append(Turn(
                speaker=role,
                text=text,
                session_id=sid,
                role=role,
                timestamp=ts,
                timestamp_raw=ts_raw,
                dia_id=f"{sid}:{j}",
                has_answer=bool(m.get("has_answer", False)),
            ))
        if st.turns:
            sessions.append(st)

    qtype = str(item.get("question_type", "")).strip()
    is_abs = qid.endswith("_abs")
    category = "adversarial" if is_abs else CATEGORY_MAP.get(qtype, "single-hop")
    answer = str(item.get("answer", "") or "")

    question = Question(
        question_id=qid,
        question=str(item.get("question", "")).strip(),
        answer=answer,
        category=category,
        evidence=[str(e) for e in (item.get("answer_session_ids") or [])],
        is_abstention=is_abs,
        question_date=parse_longmemeval_datetime(str(item.get("question_date", ""))),
        raw_category=qtype,
        meta={"question_type": qtype},
    )

    return Conversation(
        conversation_id=qid,
        sessions=sessions,
        questions=[question],
        speakers=sorted({t.speaker for s in sessions for t in s.turns}),
        dataset=DATASET,
        meta={"question_type": qtype, "n_sessions": len(sessions)},
    )


def load(
    *,
    split: str = "longmemeval_oracle",
    limit: Optional[int] = None,
    full: bool = False,
    seed: int = 0,
    allow_download: bool = True,
) -> List[Conversation]:
    """Load a LongMemEval split as one :class:`Conversation` per item.

    ``limit`` caps the number of *items* (questions); ``full=True`` keeps all
    500. Selection is deterministic for a given ``seed``.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown LongMemEval split {split!r}; choose from {sorted(SPLITS)}")
    spec = SPLITS[split]
    data = load_json_cached(spec["filename"], spec["urls"], allow_download=allow_download)
    items = list(data)

    if not full and limit and limit < len(items):
        rng = random.Random(seed)
        idx = list(range(len(items)))
        rng.shuffle(idx)
        idx = sorted(idx[: int(limit)])
        items = [items[i] for i in idx]

    return [_build_conversation(it) for it in items]


__all__ = ["load", "DATASET", "SPLITS", "CATEGORY_MAP"]
