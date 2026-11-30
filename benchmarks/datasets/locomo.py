"""LoCoMo loader (``locomo10.json``).

LoCoMo ships 10 very-long multi-session conversations (up to ~35 sessions and
~300 turns each) plus ~1990 questions. Each raw sample looks like::

    {
      "sample_id": "conv-26",
      "conversation": {
          "speaker_a": "Caroline", "speaker_b": "Melanie",
          "session_1_date_time": "1:56 pm on 8 May, 2023",
          "session_1": [{"speaker": "...", "dia_id": "D1:1", "text": "..."}, ...],
          "session_2": [...], ...
      },
      "qa": [{"question": "...", "answer": "...", "evidence": ["D1:3"],
              "category": 2}, ...]
    }

Category integers map onto the shared vocabulary as::

    1 -> multi-hop      2 -> temporal     3 -> open-domain
    4 -> single-hop     5 -> adversarial

Category-5 ("adversarial") items carry no ``answer`` field -- only an
``adversarial_answer`` distractor -- so they are graded as *abstention /
not-fooled* rather than by exact match.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from ._io import load_json_cached, parse_locomo_datetime
from .schema import Conversation, Question, Session, Turn

DATASET = "locomo"
FILENAME = "locomo10.json"
URLS = [
    "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
]

#: LoCoMo integer category -> normalised category.
CATEGORY_MAP: Dict[int, str] = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}


def _iter_sessions(conv: Dict[str, Any]):
    """Yield ``(index, timestamp_raw, turns)`` for each present ``session_N``."""
    n = 1
    while f"session_{n}" in conv:
        yield n, conv.get(f"session_{n}_date_time", ""), conv.get(f"session_{n}") or []
        n += 1


def _build_conversation(sample: Dict[str, Any]) -> Conversation:
    conv = sample.get("conversation") or {}
    cid = str(sample.get("sample_id", "locomo"))
    speakers = [s for s in (conv.get("speaker_a"), conv.get("speaker_b")) if s]

    sessions: List[Session] = []
    for n, ts_raw, turns in _iter_sessions(conv):
        sid = f"{cid}:session_{n}"
        ts = parse_locomo_datetime(ts_raw)
        st = Session(session_id=sid, timestamp=ts, timestamp_raw=ts_raw or "")
        for t in turns:
            text = (t.get("text") or "").strip()
            if not text:
                continue
            st.turns.append(Turn(
                speaker=str(t.get("speaker", "")),
                text=text,
                session_id=sid,
                role="user",  # both LoCoMo participants assert personal facts
                timestamp=ts,
                timestamp_raw=ts_raw or "",
                dia_id=str(t.get("dia_id", "")),
            ))
        if st.turns:
            sessions.append(st)

    questions: List[Question] = []
    for i, raw in enumerate(sample.get("qa") or []):
        cat_int = raw.get("category")
        category = CATEGORY_MAP.get(int(cat_int), "single-hop") if cat_int is not None else "single-hop"
        adversarial = category == "adversarial"
        answer = raw.get("answer", "") or ""
        questions.append(Question(
            question_id=f"{cid}:q{i}",
            question=(raw.get("question") or "").strip(),
            answer=str(answer),
            category=category,
            evidence=[str(e) for e in (raw.get("evidence") or [])],
            is_abstention=adversarial,
            adversarial_answer=str(raw.get("adversarial_answer", "") or ""),
            raw_category=cat_int,
        ))

    return Conversation(
        conversation_id=cid,
        sessions=sessions,
        questions=questions,
        speakers=speakers,
        dataset=DATASET,
        meta={"n_qa": len(questions)},
    )


def load(
    *,
    limit: Optional[int] = None,
    full: bool = False,
    seed: int = 0,
    allow_download: bool = True,
) -> List[Conversation]:
    """Load LoCoMo conversations, optionally sub-sampling the questions.

    ``limit`` caps the **total number of questions** across all conversations
    (25-50 gives a fast smoke run); whole conversations are kept so the memory
    graph a question needs is always present. Selection is deterministic for a
    given ``seed``. ``full=True`` ignores ``limit`` and keeps every question.
    """
    data = load_json_cached(FILENAME, URLS, allow_download=allow_download)
    conversations = [_build_conversation(s) for s in data]

    if full or not limit:
        return conversations

    # Flatten (conversation, question) pairs, shuffle deterministically, take N,
    # then re-group so each kept conversation retains all its sessions.
    pairs = [(ci, qi) for ci, c in enumerate(conversations) for qi in range(len(c.questions))]
    rng = random.Random(seed)
    rng.shuffle(pairs)
    chosen = pairs[: int(limit)]
    by_conv: Dict[int, List[int]] = {}
    for ci, qi in chosen:
        by_conv.setdefault(ci, []).append(qi)

    out: List[Conversation] = []
    for ci, q_idx in by_conv.items():
        c = conversations[ci]
        out.append(Conversation(
            conversation_id=c.conversation_id,
            sessions=c.sessions,
            questions=[c.questions[i] for i in sorted(q_idx)],
            speakers=c.speakers,
            dataset=c.dataset,
            meta=c.meta,
        ))
    return out


__all__ = ["load", "DATASET", "CATEGORY_MAP"]
