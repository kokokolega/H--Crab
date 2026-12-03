"""Golden starter eval slice (tiny, offline, hand-authored).

A deliberately small, human-verified slice that stresses the behaviours the
larger published benchmarks do **not** isolate cleanly, so a regression shows up
in seconds instead of after a long LoCoMo run:

* **Multilingual / code-mixed text** -- Hinglish (romanised Hindi + English) and
  English-Spanish utterances, plus questions posed in Hinglish.
* **Knowledge-update** -- a later turn supersedes an earlier belief (a move, a
  job change) so the *current* value must win.
* **Temporal** -- questions whose answer is a date or duration taken from the
  turn's session time.
* **Abstention** -- questions with no answer in memory (must decline, not guess).

It ships as data (no download, no network) and uses the exact same schemas and
categories as the loaders for LoCoMo / LongMemEval, so it runs through the
identical harness, reader and judge. It is a *starter* slice, not a benchmark:
the sample is tiny (its accuracy CI is wide) and the answers were authored by
hand, so treat it as a smoke/regression signal, not a leaderboard number.
"""

from __future__ import annotations

import random
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .schema import Conversation, Question, Session, Turn

DATASET = "golden"


def _epoch(day: str) -> float:
    """``"2024-03-01"`` -> epoch seconds (UTC, midnight)."""
    return datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()


def _session(day: str, turns: List[Turn]) -> Session:
    ts = _epoch(day)
    for t in turns:
        t.timestamp = ts
    return Session(session_id=f"{day}", timestamp=ts, timestamp_raw=day, turns=turns)


def _t(speaker: str, text: str, dia_id: str, day: str) -> Turn:
    return Turn(speaker=speaker, text=text, session_id=day, role="user",
                timestamp=_epoch(day), timestamp_raw=day, dia_id=dia_id)


def _hinglish() -> Conversation:
    conv = Conversation(
        conversation_id="golden-hinglish",
        sessions=[
            _session("2024-03-01", [
                _t("Rohan", "Mera naam Rohan hai aur main Pune mein rehta hoon.", "D1:1", "2024-03-01"),
                _t("Priya", "Main Priya hoon. Mera ek Pomeranian dog hai jiska naam Coco hai.", "D1:2", "2024-03-01"),
                _t("Rohan", "Main har subah 6 baje running ke liye jaata hoon.", "D1:3", "2024-03-01"),
            ]),
            _session("2024-04-15", [
                _t("Rohan", "Update: ab main Pune se Bangalore shift ho gaya hoon.", "D2:1", "2024-04-15"),
                _t("Priya", "Great! Main ab ek fintech startup mein kaam karti hoon, naam 'PayFlow' hai.", "D2:2", "2024-04-15"),
            ]),
            _session("2024-06-20", [
                _t("Priya", "Coco ab 3 saal ki ho gayi hai.", "D3:1", "2024-06-20"),
                _t("Rohan", "Pichle hafte main Goa ghuma, wahan 5 din ruka.", "D3:2", "2024-06-20"),
            ]),
            _session("2024-08-05", [
                _t("Priya", "Main ab PayFlow chhod kar naye company 'NimbusAI' join kar liya.", "D4:1", "2024-08-05"),
                _t("Rohan", "Main ab Bangalore mein apne office ke paas rehta hoon.", "D4:2", "2024-08-05"),
            ]),
        ],
        speakers=["Rohan", "Priya"],
        dataset=DATASET,
        meta={"language": "hinglish", "note": "multilingual code-mixed starter slice"},
    )
    conv.questions = [
        Question(question_id="gh:q1", question="What is the name of Priya's dog?",
                 answer="Coco", category="single-hop", evidence=["D1:2"]),
        Question(question_id="gh:q2", question="Which company does Priya currently work at?",
                 answer="NimbusAI", category="knowledge-update", evidence=["D4:1", "D2:2"]),
        Question(question_id="gh:q3", question="Which city does Rohan currently live in?",
                 answer="Bangalore", category="knowledge-update", evidence=["D4:2", "D2:1"]),
        Question(question_id="gh:q4", question="In which month and year did Rohan move to Bangalore?",
                 answer="April 2024", category="temporal", evidence=["D2:1"]),
        Question(question_id="gh:q5", question="How many days did Rohan spend in Goa?",
                 answer="5", category="temporal", evidence=["D3:2"]),
        Question(question_id="gh:q6", question="How old is Coco?",
                 answer="3", category="single-hop", evidence=["D3:1"]),
        Question(question_id="gh:q7",
                 question="Does the owner of Coco currently work at NimbusAI?",
                 answer="Yes", category="multi-hop", evidence=["D1:2", "D4:1"]),
        Question(question_id="gh:q8", question="Rohan ab kis sheher mein rehta hai?",
                 answer="Bangalore", category="knowledge-update", evidence=["D4:2"]),
        Question(question_id="gh:q9", question="Which cricket team does Rohan support?",
                 answer="", category="adversarial", evidence=[], is_abstention=True,
                 adversarial_answer="Mumbai Indians"),
        Question(question_id="gh:q10", question="Rohan ki favourite cricket team kaun hai?",
                 answer="", category="adversarial", evidence=[], is_abstention=True,
                 adversarial_answer="Mumbai Indians"),
    ]
    return conv


def _spanish() -> Conversation:
    conv = Conversation(
        conversation_id="golden-spanish",
        sessions=[
            _session("2024-02-10", [
                _t("Sofia", "Hola, me llamo Sofia y vivo en Madrid.", "E1:1", "2024-02-10"),
                _t("Marco", "Yo soy Marco. Mi comida favorita es la paella.", "E1:2", "2024-02-10"),
            ]),
            _session("2024-05-02", [
                _t("Sofia", "Me mudé a Barcelona en abril de 2024.", "E2:1", "2024-05-02"),
            ]),
        ],
        speakers=["Sofia", "Marco"],
        dataset=DATASET,
        meta={"language": "spanish", "note": "english-spanish code-mixed starter slice"},
    )
    conv.questions = [
        Question(question_id="gs:q1", question="Where does Sofia live now?",
                 answer="Barcelona", category="knowledge-update", evidence=["E2:1"]),
        Question(question_id="gs:q2", question="What is Marco's favourite food?",
                 answer="paella", category="single-hop", evidence=["E1:2"]),
        Question(question_id="gs:q3", question="When did Sofia move to Barcelona?",
                 answer="April 2024", category="temporal", evidence=["E2:1"]),
        Question(question_id="gs:q4", question="Where did Sofia live before moving?",
                 answer="Madrid", category="single-hop", evidence=["E1:1"]),
    ]
    return conv


def _all() -> List[Conversation]:
    return [_hinglish(), _spanish()]


def load(
    *,
    limit: Optional[int] = None,
    full: bool = False,
    seed: int = 0,
    allow_download: bool = True,
) -> List[Conversation]:
    """Return the hand-authored golden conversations (no download).

    ``limit`` caps the total number of *questions* (deterministic for a given
    ``seed``); ``full=True`` keeps them all.
    """
    convs = _all()
    if full or not limit:
        return convs
    total = sum(len(c.questions) for c in convs)
    if limit >= total:
        return convs
    pairs = [(ci, qi) for ci, c in enumerate(convs) for qi in range(len(c.questions))]
    random.Random(seed).shuffle(pairs)
    keep: Dict[int, List[int]] = {}
    for ci, qi in pairs[: int(limit)]:
        keep.setdefault(ci, []).append(qi)
    out: List[Conversation] = []
    for ci in sorted(keep):
        c = convs[ci]
        out.append(Conversation(
            conversation_id=c.conversation_id, sessions=c.sessions,
            questions=[c.questions[i] for i in sorted(keep[ci])],
            speakers=c.speakers, dataset=c.dataset, meta=c.meta,
        ))
    return out


__all__ = ["load", "DATASET", "_all"]
