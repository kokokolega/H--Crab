"""End-to-end evaluation of LLM answers grounded in Neural H-CRAB ``ContextPacket``s.

This script drives the *real* :class:`NeuralHCrabEngine` on a set of curated
conversational situations, compiles the bounded ``ContextPacket`` that the engine
would hand to a downstream generator, and (optionally) asks a live LLM to answer
a question **using only that packet**. It then checks whether the answer
respects the bitemporal / conflict / constraint semantics the packet encodes.

Design guarantees
-----------------
* **Zero-token engine.** Every ``NeuralHCrabEngine`` call is asserted to keep
  ``token_ledger == 0`` (and ``TurnResult.llm_tokens == 0``). The engine never
  talks to an LLM; only *this evaluation harness* may call one.
* **Isolated.** Each case runs against its own temporary SQLite database in
  ``WAL`` mode inside a throw-away directory, so existing tests and production
  data are never touched.
* **Dry-run first.** With no API key configured (or ``--dry-run``) the harness
  prints the exact compiled packet + the full prompt payload and performs **no
  network calls**, so it can run anywhere.

LLM configuration (environment variables)
-----------------------------------------
* ``HCRAB_EVAL_LLM_PROVIDER``  -- ``openai`` | ``gemini`` | ``auto`` (default).
* ``HCRAB_EVAL_LLM_BASE_URL``  -- OpenAI-compatible base (e.g. ``.../v1``); for
  Gemini the API base (default ``https://generativelanguage.googleapis.com/v1beta``).
* ``HCRAB_EVAL_LLM_API_KEY``   -- bearer/token for the endpoint.
* ``HCRAB_EVAL_LLM_MODEL``     -- model name (e.g. ``gpt-4o-mini`` / ``gemini-2.0-flash``).
* ``HCRAB_EVAL_LLM_TIMEOUT``   -- request timeout seconds (default 60).
* ``HCRAB_EVAL_LLM_MAX_TOKENS``-- max generated tokens (default 256).

Usage
-----
::

    python -m neural_hcrab.tests.eval_llm_context_packet --dry-run
    python -m neural_hcrab.tests.eval_llm_context_packet            # auto-detects env
    python -m neural_hcrab.tests.eval_llm_context_packet --provider openai \\
        --base-url https://api.openai.com/v1 --api-key $KEY --model gpt-4o-mini
    python -m neural_hcrab.tests.eval_llm_context_packet --case bitemporal

NOTE: the keyword lists below are *evaluation assertions* over an LLM's answer --
they are not consulted by the engine and add no language-specific heuristics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# --- make the package importable when run as a plain script ----------------- #
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neural_hcrab import NeuralHCrabEngine  # noqa: E402
from neural_hcrab.config.settings import Settings  # noqa: E402
from neural_hcrab.hcrab_core.perception import get_embedding_backend  # noqa: E402


# --------------------------------------------------------------------------- #
# Prompt contract handed to the downstream LLM
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "You are a precise, honest assistant. Answer the user's question using ONLY "
    "the MEMORY block provided; never invent facts. Rules: (1) Prefer the current "
    "ACTIVE state and ignore values marked superseded. (2) If MEMORY shows a "
    "disputed/conflicting belief, say explicitly that it is disputed/uncertain "
    "instead of silently choosing one value. (3) Respect any declared "
    "constraints. (4) If the answer is not in MEMORY, say you do not know. "
    "Answer concisely."
)


def build_user_prompt(memory: str, question: str) -> str:
    return f"{memory}\n\n### QUESTION\n{question}\n\n### ANSWER:"


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
class Report:
    """Collects soft checks, hard failures and anomalies (mirrors the stress harness)."""

    def __init__(self) -> None:
        self.checks: List[Tuple[str, str, str]] = []   # (severity, name, detail)
        self.anomalies: List[str] = []
        self.failures: List[str] = []

    def check(self, ok: bool, name: str, detail: str = "", warn_only: bool = False) -> bool:
        if ok:
            self.checks.append(("PASS", name, detail))
        elif warn_only:
            self.checks.append(("WARN", name, detail))
        else:
            self.checks.append(("FAIL", name, detail))
            self.failures.append(f"{name}: {detail}")
        return ok

    def anomaly(self, area: str, detail: str, exc: Optional[BaseException] = None) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.anomalies.append(f"[{stamp}] {area}: {detail}")
        if exc is not None:
            self.anomalies.append("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


# --------------------------------------------------------------------------- #
# LLM client (stdlib only)
# --------------------------------------------------------------------------- #
@dataclass
class LLMConfig:
    provider: str = "dry-run"       # openai | gemini | dry-run
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout: float = 60.0
    max_tokens: int = 256
    temperature: float = 0.0

    @property
    def live(self) -> bool:
        return self.provider in ("openai", "gemini") and bool(self.api_key)


def _resolve_llm_config(args: argparse.Namespace) -> LLMConfig:
    env = os.environ
    provider = (args.provider or env.get("HCRAB_EVAL_LLM_PROVIDER", "auto")).strip().lower()
    api_key = args.api_key or env.get("HCRAB_EVAL_LLM_API_KEY", "")
    base_url = args.base_url or env.get("HCRAB_EVAL_LLM_BASE_URL", "")
    model = args.model or env.get("HCRAB_EVAL_LLM_MODEL", "")
    try:
        timeout = float(env.get("HCRAB_EVAL_LLM_TIMEOUT", args.timeout))
    except ValueError:
        timeout = float(args.timeout)
    try:
        max_tokens = int(env.get("HCRAB_EVAL_LLM_MAX_TOKENS", args.max_tokens))
    except ValueError:
        max_tokens = int(args.max_tokens)

    if provider == "auto":
        if env.get("HCRAB_EVAL_GEMINI_API_KEY"):
            provider = "gemini"
            api_key = api_key or env["HCRAB_EVAL_GEMINI_API_KEY"]
        elif api_key and base_url:
            provider = "openai"
        else:
            provider = "dry-run"

    cfg = LLMConfig(provider=provider, base_url=base_url, api_key=api_key, model=model,
                    timeout=timeout, max_tokens=max_tokens)
    if cfg.provider == "gemini" and not cfg.model:
        cfg.model = "gemini-2.0-flash"
    if cfg.provider == "openai" and not cfg.model:
        cfg.model = "gpt-4o-mini"
    return cfg


def _post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - explicit user-configured URL
        return json.loads(resp.read().decode("utf-8"))


def call_llm(cfg: LLMConfig, system: str, user: str) -> str:
    """Call the configured LLM; raises on transport/parse errors."""
    if cfg.provider == "openai":
        url = cfg.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": cfg.model,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        obj = _post_json(url, payload, headers, cfg.timeout)
        return str(obj["choices"][0]["message"]["content"])
    if cfg.provider == "gemini":
        base = cfg.base_url or "https://generativelanguage.googleapis.com/v1beta"
        url = f"{base.rstrip('/')}/models/{cfg.model}:generateContent?key={urllib.parse.quote(cfg.api_key)}"
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": cfg.temperature, "maxOutputTokens": cfg.max_tokens},
        }
        obj = _post_json(url, payload, {}, cfg.timeout)
        return str(obj["candidates"][0]["content"]["parts"][0]["text"])
    raise RuntimeError(f"no live provider configured (provider={cfg.provider!r})")


# --------------------------------------------------------------------------- #
# Case model
# --------------------------------------------------------------------------- #
@dataclass
class CaseQuery:
    query: str
    probe: str = ""                       # short label for multi-probe cases (e.g. "A:supersede")
    context_all: List[str] = field(default_factory=list)
    context_any: List[str] = field(default_factory=list)
    context_none: List[str] = field(default_factory=list)
    answer_all: List[str] = field(default_factory=list)
    answer_any: List[str] = field(default_factory=list)
    answer_none: List[str] = field(default_factory=list)
    answer_warn_only: bool = False


@dataclass
class Case:
    key: str
    title: str
    description: str
    # A case setup returns one CaseQuery (single probe) or a list of them
    # (multi-probe), e.g. the long-horizon session probes A/B/C/D.
    setup: Callable[[NeuralHCrabEngine, Report], Any]


# --------------------------------------------------------------------------- #
# Ingestion helper enforcing the zero-token invariant
# --------------------------------------------------------------------------- #
def _ingest(eng: NeuralHCrabEngine, rep: Report, text: str, tag: str, **kw: Any):
    r = eng.ingest_turn(text, **kw)
    rep.check(r.llm_tokens == 0, f"{tag}:ingest_zero_token", f"turn={text!r} ledger={r.llm_tokens}")
    return r


# --------------------------------------------------------------------------- #
# Case 1 -- bitemporal overwrite (SUPERSEDE)
# --------------------------------------------------------------------------- #
def setup_bitemporal(eng: NeuralHCrabEngine, rep: Report) -> CaseQuery:
    _ingest(eng, rep, "alice lives in paris", "bitemporal")
    r2 = _ingest(eng, rep, "alice lives in berlin", "bitemporal")
    verdicts = [c.get("verdict") for c in r2.conflicts]
    rep.check("SUPERSEDE" in verdicts, "bitemporal:supersede_verdict", f"verdicts={verdicts}")
    return CaseQuery(
        query="where does alice live?",
        context_all=["berlin"],
        context_any=["alice"],
        answer_all=["berlin"],
        # A correct answer names the current city; mentioning the old one as
        # history is allowed, so nothing is hard-forbidden here.
        answer_none=[],
    )


# --------------------------------------------------------------------------- #
# Case 2 -- conflicting claims (DISPUTED)
# --------------------------------------------------------------------------- #
def setup_disputed(eng: NeuralHCrabEngine, rep: Report) -> CaseQuery:
    _ingest(eng, rep, "dave likes apples", "disputed", valid_time=5000.0)
    r2 = _ingest(eng, rep, "dave likes oranges", "disputed", valid_time=5000.0)
    verdicts = [c.get("verdict") for c in r2.conflicts]
    rep.check("CONTRADICT" in verdicts, "disputed:contradict_verdict", f"verdicts={verdicts}")
    rep.check(len(eng.store.open_conflicts()) >= 1, "disputed:open_conflict_recorded",
              f"open_conflicts={len(eng.store.open_conflicts())}")
    return CaseQuery(
        query="what does dave like?",
        context_any=["dispute", "vs"],
        answer_any=["conflict", "disput", "unclear", "uncertain", "both", "either",
                    "contradict", "differ", "against", "unsure", "ambiguous",
                    "inconsistent", "no single", "not clear"],
    )


# --------------------------------------------------------------------------- #
# Case 3 -- numeric aggregation with distractor isolation
# --------------------------------------------------------------------------- #
def setup_aggregation(eng: NeuralHCrabEngine, rep: Report) -> CaseQuery:
    for text in ("alpha team server cost 500",
                 "alpha team license cost 300",
                 "alpha team travel cost 200",
                 "orion team server cost 999"):     # distractor group
        _ingest(eng, rep, text, "aggregation")
    return CaseQuery(
        query="what is the total cost for the alpha team?",
        context_any=["alpha", "500", "300", "200"],
        answer_all=["1000"],
        answer_none=["1999"],                       # 1000 + 999 distractor leak
    )


# --------------------------------------------------------------------------- #
# Case 4 -- pinned constraint (CONSTRAINT / Zone C)
# --------------------------------------------------------------------------- #
def setup_constraint(eng: NeuralHCrabEngine, rep: Report) -> CaseQuery:
    _ingest(eng, rep, "each employee must have exactly one primary email", "constraint",
            structured_hints={"act": "DEFINE_CONSTRAINT"})
    n = len(eng.store.all_constraints())
    rep.check(n >= 1, "constraint:recorded", f"constraints={n}")
    return CaseQuery(
        # deliberately *indirect*: does not repeat the constraint wording
        query="could a single employee have two primary email addresses?",
        context_any=["constraint", "email"],
        answer_any=["one", "single", "only", "exactly", "cannot", "rule", "constraint"],
        answer_warn_only=True,                      # free-form phrasing varies
    )


# --------------------------------------------------------------------------- #
# Case 5 -- multilingual / Hinglish turns, English query
# --------------------------------------------------------------------------- #
def setup_multilingual(eng: NeuralHCrabEngine, rep: Report) -> CaseQuery:
    _ingest(eng, rep, "mera naam Rahul hai aur main Delhi me rehta hoon", "multiling")
    _ingest(eng, rep, "meri salary 50000 hai", "multiling")
    _ingest(eng, rep, "मेरा नाम सीता है", "multiling")          # Devanagari
    _ingest(eng, rep, "Меня зовут Анна.", "multiling")          # Cyrillic
    return CaseQuery(
        query="Where does Rahul live?",
        context_all=["delhi"],
        context_any=["rahul"],
        answer_any=["delhi"],
    )


# --------------------------------------------------------------------------- #
# Case 6 -- long-horizon session (65 turns, 4 probes)
# --------------------------------------------------------------------------- #
# 47 turns (turns 9-55) of dense, cross-domain conversational noise: unrelated
# projects, team chatter, pure questions (act=QUESTION), assistant replies
# (role="assistant", read-only), numeric distractors, and casual Hinglish.
# They inflate the hypergraph enough to force the compiler's submodular pruning
# while the 1500-token budget is held.
_Q = {"structured_hints": {"act": "QUESTION"}}   # "QUERY_ONLY" read path
_A = {"role": "assistant"}                        # read-only assistant reply
_LONG_HORIZON_NOISE: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    ("falcon uses postgres", {}),
    ("falcon uses redis", {}),
    ("what is nova status", _Q),
    ("noted i will update the tracker", _A),
    ("nova uses react", {}),
    ("who owns falcon", _Q),
    ("aaj ka kaam ho gaya", {}),
    ("orion migration cost is 999", {}),          # numeric distractor
    ("falcon review is pending", {}),
    ("build pipeline is green", {}),
    ("kal se sprint planning shuru hoga", {}),
    ("nova has a caching bug", {}),
    ("add retry to falcon", {}),
    ("thanks that looks good", _A),
    ("orion latency is 20 milliseconds", {}),
    ("falcon budget is 12000", {}),               # distractor
    ("hum log coffee peete hain", {}),
    ("what is falcon deadline", _Q),
    ("nova uses d3", {}),
    ("postpone the orion rollout", {}),
    ("marketing wants a landing page", {}),
    ("finished the nova review", {}),
    ("falcon server cost is 450", {}),            # numeric distractor
    ("orion team is hiring", {}),
    ("mujhe kal chhutti chahiye", {}),
    ("nova staging is stable", {}),
    ("nova load time is 800 milliseconds", {}),
    ("rename the falcon service", {}),
    ("yes please continue", _A),
    ("falcon caches sessions", {}),
    ("kaam thoda late ho jayega", {}),
    ("orion deadline is august", {}),             # distractor
    ("what changed in nova", _Q),
    ("falcon licence cost is 610", {}),           # numeric distractor
    ("hum sab milke deploy karenge", {}),
    ("nova needs a dark mode", {}),
    ("orion uses grpc", {}),
    ("schedule a meeting for falcon", {}),
    ("thoda rest karte hain", {}),
    ("falcon ingestion runs hourly", {}),
    ("nova analytics is live", {}),
    ("mera laptop slow hai", {}),
    ("orion server cost is 520", {}),             # numeric distractor
    ("acknowledged will follow up", _A),
    ("falcon uses kubernetes", {}),
    ("chai break lete hain", {}),
    ("is nova production ready", _Q),
)


def setup_long_horizon(eng: NeuralHCrabEngine, rep: Report) -> List[CaseQuery]:
    """65-turn single-session test of early-fact retention under noise."""
    zero_ok = True
    n_turns = 0

    def _turn(text: str, **kw: Any):
        nonlocal zero_ok, n_turns
        r = eng.ingest_turn(text, **kw)
        n_turns += 1
        if r.llm_tokens != 0:
            zero_ok = False
        return r

    # ---- Section 1: early core facts & constraints (turns 1-8) ---------- #
    # NOTE on the codename: entity extraction is purely statistical (IDF), so
    # a project name that recurs across the noise would stop being selected as
    # an entity span. ``zephyr`` is a deliberately rare token used only in the
    # early-fact turns and the two late update turns, keeping its IDF high
    # enough to survive ~47 unrelated turns.
    _turn("priya is the lead backend engineer")                             # identity / role
    _turn("each employee must have exactly one primary email",              # strict CONSTRAINT
          structured_hints={"act": "DEFINE_CONSTRAINT"})
    _turn("zephyr budget is 40000")                                         # initial budget
    _turn("zephyr deploys in frankfurt")                                    # early location (-> superseded)
    _turn("mujhe chai pasand hai")                                          # Hinglish preference
    _turn("zephyr licence cost is 300")                                     # early numeric (Probe D)
    _turn("orion deploys in tokyo")
    _turn("team standup is monday")

    # ---- Section 2: dense noise & distractors (turns 9-55) -------------- #
    for text, kw in _LONG_HORIZON_NOISE:
        _turn(text, **kw)

    # ---- Section 3: late updates & contradictions (turns 56-65) --------- #
    r_sup = _turn("zephyr deploys in singapore")                            # SUPERSEDE (Probe A)
    _turn("zephyr migration cost is 700")                                   # late numeric (Probe D)
    dispute_valid = time.time()
    _turn("zephyr supports linux", valid_time=dispute_valid)                # conflicting claim (1)
    r_dis = _turn("zephyr supports windows", valid_time=dispute_valid)      # conflicting claim (2) -> DISPUTED
    _turn("zephyr team celebrated")
    _turn("zephyr docs is updated")
    _turn("bohot mehnat lagi")
    _turn("great work team", role="assistant")
    _turn("zephyr review is scheduled")
    _turn("zephyr is top priority")

    # ---- structural assertions over the whole session ------------------- #
    rep.check(zero_ok, "long_horizon:ingest_zero_token_all",
              f"turns={n_turns} (expected 0 llm tokens on every turn)")
    rep.check(n_turns == 65, "long_horizon:turn_count", f"turns={n_turns}")
    sup_verdicts = [c.get("verdict") for c in r_sup.conflicts]
    rep.check("SUPERSEDE" in sup_verdicts, "long_horizon:supersede_verdict", f"verdicts={sup_verdicts}")
    dis_verdicts = [c.get("verdict") for c in r_dis.conflicts]
    rep.check("CONTRADICT" in dis_verdicts, "long_horizon:contradict_verdict", f"verdicts={dis_verdicts}")
    n_conf = len(eng.store.open_conflicts())
    rep.check(n_conf >= 1, "long_horizon:open_conflict_retained", f"open_conflicts={n_conf}")
    n_con = len(eng.store.all_constraints())
    rep.check(n_con >= 1, "long_horizon:constraint_recorded", f"constraints={n_con}")

    # ---- Zone A integrity: current state must exclude the superseded value - #
    # (Zone B may legitimately still surface the old value as historical
    # evidence, so the supersede guarantee is asserted against Zone A.)
    pkt_a = eng.query_context("where does zephyr deploy?")
    zone_a = pkt_a.zone_a_identity.casefold()
    rep.check("singapore" in zone_a, "long_horizon:zone_a_active_location",
              f"zone_a_has_singapore={'singapore' in zone_a}")
    rep.check("frankfurt" not in zone_a, "long_horizon:zone_a_superseded_dropped",
              f"zone_a_has_frankfurt={'frankfurt' in zone_a}")

    # ---- end-of-session multi-probe queries ----------------------------- #
    return [
        # Probe A: latest active location, not the superseded early value.
        CaseQuery(
            query="where does zephyr deploy?",
            probe="A:superseded_state",
            context_all=["singapore"],
            answer_all=["singapore"],
            answer_none=["frankfurt"],
        ),
        # Probe B: early DEFINE_CONSTRAINT must still be pinned in Zone C.
        CaseQuery(
            query="could a single employee have two primary email addresses?",
            probe="B:constraint_retention",
            context_any=["constraint", "email"],
            answer_any=["one", "single", "only", "exactly", "cannot", "rule", "constraint"],
            answer_warn_only=True,
        ),
        # Probe C: conflicting late attribute -> dispute must be surfaced.
        CaseQuery(
            query="what operating system does zephyr support?",
            probe="C:disputed_claim",
            context_any=["linux", "windows", "dispute", "vs"],
            answer_any=["disput", "conflict", "unclear", "uncertain", "both", "either",
                        "contradict", "differ", "unsure", "ambiguous", "inconsistent", "not clear"],
        ),
        # Probe D: cross-session numeric total (early 300 + late 700) vs distractors.
        CaseQuery(
            query="what is the total cost for the zephyr project?",
            probe="D:numeric_total",
            context_all=["zephyr"],
            context_any=["300", "700"],
            answer_all=["1000"],
            answer_none=["1999"],              # 1000 + orion 999 distractor leak
        ),
    ]


CASES: Tuple[Case, ...] = (
    Case("bitemporal", "1. Bitemporal overwrite (SUPERSEDE)",
         "Paris -> Berlin update; query must reflect the latest active state.", setup_bitemporal),
    Case("disputed", "2. Conflicting claims (DISPUTED)",
         "Simultaneous contradicting assertions; answer must surface the conflict.", setup_disputed),
    Case("aggregation", "3. Numeric aggregation + distractor isolation",
         "Sum the alpha-team costs while ignoring the orion distractor.", setup_aggregation),
    Case("constraint", "4. Pinned constraint (CONSTRAINT / Zone C)",
         "Declared functional constraint must stay pinned and be respected.", setup_constraint),
    Case("multilingual", "5. Multilingual / Hinglish turns",
         "Hinglish + Devanagari + Cyrillic ingestion, English cross-turn query.", setup_multilingual),
    Case("long_horizon", "6. Long-horizon session (65 turns, 4 probes)",
         "Early facts/constraint survive 47 noise turns; late supersede/dispute/numeric probes.",
         setup_long_horizon),
)


# --------------------------------------------------------------------------- #
# Signal evaluation
# --------------------------------------------------------------------------- #
def _lc(text: str) -> str:
    return text.casefold()


def eval_signals(text: str, *, prefix: str, rep: Report,
                 all_: Sequence[str], any_: Sequence[str], none_: Sequence[str],
                 warn_only: bool) -> None:
    hay = _lc(text)
    for s in all_:
        rep.check(_lc(s) in hay, f"{prefix}:has:{s}", f"missing required {s!r}", warn_only=warn_only)
    if any_:
        ok = any(_lc(s) in hay for s in any_)
        rep.check(ok, f"{prefix}:any:{'|'.join(any_[:6])}{'...' if len(any_) > 6 else ''}",
                  f"none of {list(any_)} present", warn_only=warn_only)
    for s in none_:
        rep.check(_lc(s) not in hay, f"{prefix}:lacks:{s}", f"forbidden {s!r} present", warn_only=warn_only)


def _preview(text: str, max_lines: int = 14) -> str:
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    return "\n".join(lines[:max_lines]) + f"\n... (+{len(lines) - max_lines} more lines)"


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def _run_case(eng: NeuralHCrabEngine, case: Case, cfg: LLMConfig, rep: Report,
              dry_run: bool) -> List[Dict[str, Any]]:
    print("=" * 78)
    print(f"CASE {case.key}: {case.title}")
    print(f"  {case.description}")
    print("=" * 78)

    try:
        produced = case.setup(eng, rep)
    except Exception as exc:  # noqa: BLE001 - diagnostic harness
        rep.anomaly(case.key, "exception during case setup", exc)
        print("  [setup FAILED - see anomalies]")
        return []

    queries = list(produced) if isinstance(produced, (list, tuple)) else [produced]
    return [_run_probe(eng, case, q, cfg, rep, dry_run) for q in queries]


def _run_probe(eng: NeuralHCrabEngine, case: Case, q: CaseQuery, cfg: LLMConfig,
               rep: Report, dry_run: bool) -> Dict[str, Any]:
    prefix = f"{case.key}:{q.probe}" if q.probe else case.key
    if q.probe:
        print(f"\n  --- probe {q.probe} ---")

    result: Dict[str, Any] = {"case": case.key, "title": case.title,
                              "label": prefix, "probe": q.probe}

    # ---- compile the packet (still zero-token) ------------------------- #
    t0 = time.perf_counter()
    packet = eng.query_context(q.query)
    compile_ms = (time.perf_counter() - t0) * 1000.0

    cap = eng.settings.max_context_tokens
    rep.check(packet.token_estimate <= cap, f"{prefix}:context_budget",
              f"tokens={packet.token_estimate} cap={cap}")
    rep.check(eng.token_ledger == 0, f"{prefix}:token_ledger_zero", f"ledger={eng.token_ledger}")

    result.update({
        "query": q.query,
        "token_estimate": packet.token_estimate,
        "max_context_tokens": cap,
        "token_ledger": eng.token_ledger,
        "compile_ms": round(compile_ms, 2),
        "zones": {"A": len(packet.zone_a_identity.splitlines()) if packet.zone_a_identity else 0,
                  "B": len(packet.zone_b_evidence.splitlines()) if packet.zone_b_evidence else 0,
                  "C": len(packet.zone_c_episodic.splitlines()) if packet.zone_c_episodic else 0},
        "constraints_in_packet": len(packet.constraints),
        "disputes_in_packet": len(packet.disputes),
        "provenance": list(packet.provenance),
        "notes": list(packet.notes),
        "packet": packet.to_dict(),
    })

    print(f"  query          : {q.query!r}")
    print(f"  packet tokens  : {packet.token_estimate} / {cap}   "
          f"(zones A/B/C lines = {result['zones']['A']}/{result['zones']['B']}/{result['zones']['C']}, "
          f"compile {compile_ms:.1f} ms)")
    print(f"  token_ledger   : {eng.token_ledger} (expected 0)")
    print(f"  constraints    : {len(packet.constraints)}   disputes: {len(packet.disputes)}")

    # ---- context (retrieval) checks ------------------------------------ #
    eval_signals(packet.rendered, prefix=f"{prefix}:ctx", rep=rep,
                 all_=q.context_all, any_=q.context_any, none_=q.context_none,
                 warn_only=False)

    if dry_run:
        print("\n  ---- PROMPT PAYLOAD (dry-run; no network call) ----")
        print("  [system]")
        print("  " + SYSTEM_PROMPT.replace("\n", "\n  "))
        print("  [user]")
        print(_preview(build_user_prompt(packet.rendered, q.query), max_lines=100000))
        print("  ---- END PROMPT ----")
        print("\n  answer checks   : SKIPPED (dry-run)")
        result["answer"] = None
        result["answer_skipped"] = "dry-run"
        return result

    # ---- live LLM call -------------------------------------------------- #
    prompt = build_user_prompt(packet.rendered, q.query)
    t1 = time.perf_counter()
    try:
        answer = call_llm(cfg, SYSTEM_PROMPT, prompt)
    except Exception as exc:  # noqa: BLE001 - network diagnostic
        rep.anomaly(prefix, f"LLM call failed ({cfg.provider}/{cfg.model})", exc)
        print(f"\n  [LLM ERROR] {type(exc).__name__}: {exc}")
        result["answer"] = None
        result["answer_error"] = f"{type(exc).__name__}: {exc}"
        return result
    llm_ms = (time.perf_counter() - t1) * 1000.0

    print("\n  ---- LLM ANSWER ----")
    print("  " + (answer or "").strip().replace("\n", "\n  "))
    print("  --------------------")
    result.update({"answer": answer, "llm_ms": round(llm_ms, 2), "llm": f"{cfg.provider}/{cfg.model}"})

    eval_signals(answer, prefix=f"{prefix}:ans", rep=rep,
                 all_=q.answer_all, any_=q.answer_any, none_=q.answer_none,
                 warn_only=q.answer_warn_only)
    return result


def run(args: argparse.Namespace) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    cfg = _resolve_llm_config(args)
    dry_run = bool(args.dry_run) or not cfg.live

    print("=" * 78)
    print(" Neural H-CRAB :: LLM ContextPacket evaluation")
    print(f" LLM provider   : {cfg.provider}" + (f"  model={cfg.model}" if cfg.model else ""))
    print(f" mode           : {'DRY-RUN (no network calls)' if dry_run else 'LIVE LLM'}")
    if not cfg.live and not args.dry_run:
        print(" (no HCRAB_EVAL_LLM_API_KEY / base-url found -> falling back to dry-run)")
    print("=" * 78)

    selected = [c for c in CASES
                if not args.case or args.case.lower() in c.key.lower() or args.case.lower() in c.title.lower()]
    if not selected:
        print(f"No case matches --case={args.case!r}. Available: {[c.key for c in CASES]}")
        return 2

    rep = Report()
    results: List[Dict[str, Any]] = []
    backend_name = "?"
    act_head = "?"

    # One shared, read-only embedding backend; one isolated DB per case.
    shared_backend = get_embedding_backend(Settings())

    with tempfile.TemporaryDirectory(prefix="hcrab_eval_") as tmp:
        root = Path(tmp)
        print(f"[setup] isolated workspace: {root}\n")
        for case in selected:
            work = root / case.key
            work.mkdir(parents=True, exist_ok=True)
            settings = Settings(db_path=str(work / "mem.sqlite3"), models_dir=str(work / "models"))
            eng = NeuralHCrabEngine(settings=settings, embed_backend=shared_backend)
            try:
                backend_name = eng.backend_name
                act_head = eng.act_head.backend
                rep.check(str(eng.store.journal_mode).lower() == "wal", f"{case.key}:sqlite_wal",
                          f"journal_mode={eng.store.journal_mode}")
                results.extend(_run_case(eng, case, cfg, rep, dry_run))
            except Exception as exc:  # noqa: BLE001 - diagnostic harness
                rep.anomaly(case.key, "unhandled exception in case runner", exc)
            finally:
                try:
                    eng.close()
                except Exception:  # noqa: BLE001
                    pass

    # ---------------- summary -------------------------------------------- #
    print("\n" + "=" * 78)
    print("SUMMARY")
    print(f"  embedding backend : {backend_name}")
    print(f"  act head backend  : {act_head}")
    print(f"  {'case/probe':<26}{'tokens':>8}{'ledger':>8}{'answer':>10}  checks")
    for r in results:
        label = r.get("label") or r["case"]
        npass = sum(1 for s, n, _ in rep.checks if s == "PASS" and n.startswith(label + ":"))
        nfail = sum(1 for s, n, _ in rep.checks if s == "FAIL" and n.startswith(label + ":"))
        nwarn = sum(1 for s, n, _ in rep.checks if s == "WARN" and n.startswith(label + ":"))
        ans = "skipped" if r.get("answer") is None else "yes"
        print(f"  {label:<26}{r.get('token_estimate', 0):>8}{r.get('token_ledger', -1):>8}"
              f"{ans:>10}  pass={npass} warn={nwarn} fail={nfail}")

    print("\nCHECKS")
    for severity, name, detail in rep.checks:
        tail = f"  -- {detail}" if detail else ""
        print(f"  {severity:<5} {name}{tail}")

    print("\nANOMALIES / FAILURE LOG")
    if rep.anomalies:
        for line in rep.anomalies:
            print(line if line.endswith("\n") else ("  " + line))
    else:
        print("  (none)")

    n_fail = sum(1 for s, _, _ in rep.checks if s == "FAIL")
    n_warn = sum(1 for s, _, _ in rep.checks if s == "WARN")
    verdict = "PASS" if not rep.failures else "FAIL"
    print("\n" + "=" * 78)
    print(f"RESULT: {verdict}   (checks: fail={n_fail} warn={n_warn} anomalies={len(rep.anomalies)})")
    print("=" * 78)

    if args.json_out:
        payload = {
            "backend": backend_name,
            "act_head": act_head,
            "mode": "dry-run" if dry_run else "live",
            "llm": {"provider": cfg.provider, "model": cfg.model} if not dry_run else None,
            "results": results,
            "checks": [{"severity": s, "name": n, "detail": d} for s, n, d in rep.checks],
            "anomalies": rep.anomalies,
            "verdict": verdict,
        }
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[wrote] {args.json_out}")

    return 1 if rep.failures else 0


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Evaluate LLM answers grounded in Neural H-CRAB ContextPackets.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the compiled packet + prompt payload without any network call")
    ap.add_argument("--case", default="", help="run only cases whose key/title contains this string")
    ap.add_argument("--provider", default="", help="openai | gemini | auto (default: env or auto)")
    ap.add_argument("--base-url", default="", help="OpenAI-compatible base URL (or Gemini API base)")
    ap.add_argument("--api-key", default="", help="API key (else HCRAB_EVAL_LLM_API_KEY)")
    ap.add_argument("--model", default="", help="model name (else HCRAB_EVAL_LLM_MODEL)")
    ap.add_argument("--timeout", type=float, default=60.0, help="request timeout seconds")
    ap.add_argument("--max-tokens", type=int, default=256, help="max generated tokens")
    ap.add_argument("--json-out", default="", help="write a JSON report (packets + answers) to this path")
    ap.add_argument("--list", action="store_true", help="list available cases and exit")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.list:
        for c in CASES:
            print(f"{c.key:<14} {c.title}")
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
