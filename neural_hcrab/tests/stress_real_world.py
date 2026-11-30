"""Realistic / adversarial / hardware-telemetry stress harness for Neural H-CRAB.

This is **not** a unit test -- it is a diagnostic + telemetry driver that pushes
the *real* :class:`NeuralHCrabEngine` through messy, multilingual, adversarial
conversational traffic on an isolated temporary SQLite database (WAL mode) so no
existing test or production data is ever touched.

Scenarios
---------
1. Messy multilingual + Hinglish stream (unpunctuated, lower-case, code-switched,
   numbers, role/schedule/deadline updates) plus Russian / Tamil / Hebrew / CJK
   turns to prove language-agnostic handling (no word lists, no crashes).
2. Bitemporal overwrites, disputes and point-in-time (``query_as_of``) checks,
   plus numeric aggregation with distractor expenses.
3. Adversarial & noisy input: pure questions, fillers/noise, assistant/system
   role messages, and critical ``DEFINE_CONSTRAINT`` rules checked for Zone-C
   pinning inside the ``1500``-token :class:`ContextPacket` cap.
4. Multi-user load (25-40 speakers) on the ``1024 MB`` byte-budgeted 2Q sparse
   LRU cache, a focused eviction micro-stress, and SQLite WAL read/write
   concurrency throughput.

Telemetry
---------
* Latency ``p50`` / ``p95`` (ms) for ``ingest_turn`` / ``query_context`` /
  ``aggregate`` / ``query_as_of``.
* Peak process RSS (MB) via ``psutil`` when available, else ``resource``
  ``getrusage`` (POSIX) or the Win32 ``GetProcessMemoryInfo`` API (Windows).
* Engine cache statistics (bytes, entries, probation/protected, evictions).
* Hard-integrity checks: ``token_ledger == 0`` and every ``ContextPacket`` within
  ``max_context_tokens``.
* A failure/anomaly log with full tracebacks.

Run
---
::

    python neural_hcrab/tests/stress_real_world.py
    python neural_hcrab/tests/stress_real_world.py --quick
    python neural_hcrab/tests/stress_real_world.py --users 40 --readers 4 --seed 11
"""

from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
import tempfile
import threading
import time
import traceback
import unicodedata
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neural_hcrab import NeuralHCrabEngine  # noqa: E402
from neural_hcrab.config.settings import Settings, estimate_token_count  # noqa: E402
from neural_hcrab.hcrab_core.hypergraph import ByteBudgetedLRUCache  # noqa: E402
from neural_hcrab.hcrab_core.schemas import ACTS  # noqa: E402


# --------------------------------------------------------------------------- #
# Telemetry primitives
# --------------------------------------------------------------------------- #
def _percentile(sorted_xs: Sequence[float], q: float) -> float:
    if not sorted_xs:
        return 0.0
    if len(sorted_xs) == 1:
        return float(sorted_xs[0])
    pos = (len(sorted_xs) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return float(sorted_xs[lo])
    return float(sorted_xs[lo] * (hi - pos) + sorted_xs[hi] * (pos - lo))


class LatencyRecorder:
    """Per-operation latency sampler (milliseconds)."""

    def __init__(self) -> None:
        self._samples: Dict[str, List[float]] = defaultdict(list)

    def record(self, op: str, ms: float) -> None:
        self._samples[op].append(float(ms))

    def count(self, op: str) -> int:
        return len(self._samples.get(op, ()))

    def summary(self) -> List[Tuple[str, int, float, float, float]]:
        rows: List[Tuple[str, int, float, float, float]] = []
        for op in sorted(self._samples):
            xs = sorted(self._samples[op])
            rows.append((op, len(xs), _percentile(xs, 0.50),
                         _percentile(xs, 0.95), xs[-1]))
        return rows


class Timer:
    """``with Timer(lat, "ingest_turn"):`` -- records elapsed ms on exit."""

    def __init__(self, lat: LatencyRecorder, op: str) -> None:
        self.lat = lat
        self.op = op

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.lat.record(self.op, (time.perf_counter() - self._t0) * 1000.0)
        return False  # never swallow exceptions


def _windows_peak_rss_mb() -> Optional[float]:
    try:
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PMC()
        counters.cb = ctypes.sizeof(counters)
        # Explicit argtypes/restype are required: without them ctypes truncates
        # the 64-bit process pseudo-handle to 32 bits and the call fails.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / 1_048_576.0
    except Exception:
        return None
    return None


def peak_rss_mb() -> Tuple[Optional[float], str]:
    """Best-effort peak RSS in MB, plus the source that produced it."""
    try:
        import psutil  # type: ignore

        return psutil.Process().memory_info().rss / 1_048_576.0, "psutil.rss"
    except Exception:
        pass
    try:
        import resource  # POSIX only

        ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB, macOS reports bytes.
        return (ru / 1_048_576.0 if sys.platform == "darwin" else ru / 1024.0), "resource.ru_maxrss"
    except Exception:
        pass
    if sys.platform.startswith("win"):
        val = _windows_peak_rss_mb()
        if val is not None:
            return val, "win32.GetProcessMemoryInfo"
    return None, "unavailable"


# --------------------------------------------------------------------------- #
# Reporting / anomaly collection
# --------------------------------------------------------------------------- #
class Report:
    """Collects scenario status, soft checks and hard-failure anomalies."""

    def __init__(self) -> None:
        self.statuses: List[Tuple[str, str]] = []          # (scenario, detail)
        self.checks: List[Tuple[str, str, str]] = []       # (severity, name, detail)
        self.anomalies: List[str] = []
        self.failures: List[str] = []

    def note(self, scenario: str, detail: str = "ok") -> None:
        self.statuses.append((scenario, detail))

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
        line = f"[{stamp}] {area}: {detail}"
        self.anomalies.append(line)
        if exc is not None:
            self.anomalies.append("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


# --------------------------------------------------------------------------- #
# Language-agnostic number extraction (used only by the *harness*)
# --------------------------------------------------------------------------- #
def numbers_in(text: str) -> List[float]:
    """Extract integer/decimal values from any script using Unicode ``Nd``."""
    out: List[float] = []
    buf: List[str] = []
    seen_dot = False

    def flush() -> None:
        nonlocal seen_dot
        if buf:
            try:
                out.append(float("".join(buf)))
            except ValueError:
                pass
            buf.clear()
        seen_dot = False

    for ch in text:
        if unicodedata.category(ch) == "Nd":
            buf.append(str(unicodedata.digit(ch)))
        elif ch == "." and buf and not seen_dot:
            buf.append(".")
            seen_dot = True
        else:
            flush()
    flush()
    return out


def _belief_fingerprint(eng: NeuralHCrabEngine) -> Dict[str, int]:
    st = eng.store.stats()
    return {k: int(st[k]) for k in
            ("entities", "predicates", "propositions", "active_propositions", "hyperedges", "episodes")}


def _sentence_of(prop: Any) -> str:
    meta = getattr(prop, "meta", None) or {}
    return str(meta.get("sentence", "") or "")


# --------------------------------------------------------------------------- #
# Scenario 1 -- messy multilingual & Hinglish stream
# --------------------------------------------------------------------------- #
HINGLISH_TURNS: Tuple[str, ...] = (
    "bhai mera laptop 45000 ka tha",
    "aaj meeting 5 baje hai office me",
    "maine kal lunch pe 700 kharch kiya",
    "mujhe ek din extra chahiye",
    "mera role ab senior engineer hai",
    "deadline 15 tarikh se 22 tarikh ho gayi",
    "boss ne kaha ki budget 2 lakh hai",
    "kal se night shift start ho raha hai",
)

OTHER_SCRIPT_TURNS: Tuple[Tuple[str, str], ...] = (
    ("ru", "Сегодня встреча в пять часов в офисе."),
    ("ru", "Моя новая роль — старший инженер."),
    ("ta", "இன்று கூட்டம் ஐந்து மணிக்கு அலுவலகத்தில்."),
    ("ta", "என் புதிய பதவி மூத்த பொறியாளர்."),
    ("he", "הפגישה היום בשעה חמש במשרד."),
    ("zh", "会议在下午五点，我的新职位是高级工程师。"),
    ("ar", "الاجتماع اليوم الساعة الخامسة في المكتب."),
)


def scenario_multilingual(eng: NeuralHCrabEngine, lat: LatencyRecorder, rep: Report) -> None:
    name = "1. multilingual & Hinglish stream"
    try:
        ingested = 0
        for i, text in enumerate(HINGLISH_TURNS):
            with Timer(lat, "ingest_turn"):
                r = eng.ingest_turn(text, speaker="hinglish_user")
            ingested += 1
            for label, t2 in OTHER_SCRIPT_TURNS:
                with Timer(lat, "ingest_turn"):
                    r2 = eng.ingest_turn(t2, speaker=f"{label}_user")
                ingested += 1
                if r2.llm_tokens != 0:
                    rep.check(False, "zero_token_multilingual", f"turn={t2!r} ledger={r2.llm_tokens}")
            if r.llm_tokens != 0:
                rep.check(False, "zero_token_hinglish", f"turn={text!r} ledger={r.llm_tokens}")
        # a numeric value must survive perception somewhere in the store
        found = set()
        for p in eng.store.active_props():
            for n in numbers_in(_sentence_of(p)):
                found.add(int(n) if n == int(n) else n)
        rep.check(45000 in found or 700 in found, "hinglish_numbers_perceived",
                  f"numbers seen={sorted(found)[:12]}", warn_only=True)
        rep.note(name, f"{ingested} turns, no crash, scripts=hinglish+ru+ta+he+zh+ar")
    except Exception as exc:  # noqa: BLE001 -- diagnostic harness
        rep.anomaly(name, "exception while ingesting multilingual stream", exc)
        rep.note(name, "FAILED (see anomaly log)")


# --------------------------------------------------------------------------- #
# Scenario 2 -- bitemporal overwrites, disputes, as-of, numeric aggregation
# --------------------------------------------------------------------------- #
def scenario_bitemporal(eng: NeuralHCrabEngine, lat: LatencyRecorder, rep: Report) -> None:
    name = "2. bitemporal overwrites / disputes / as-of"
    try:
        with Timer(lat, "ingest_turn"):
            r1 = eng.ingest_turn("alice lives in paris", speaker="bi")
        with Timer(lat, "ingest_turn"):
            r2 = eng.ingest_turn("alice lives in berlin", speaker="bi")

        superseded = any(c.get("verdict") == "SUPERSEDE" for c in r2.conflicts)
        rep.check(superseded, "bitemporal_supersede",
                  f"conflicts={[c.get('verdict') for c in r2.conflicts]}")

        # point-in-time on the transaction axis: mid-way should still be Paris.
        mid = (r1.tx_time + r2.tx_time) / 2.0
        with Timer(lat, "query_as_of"):
            snap_mid = eng.query_as_of(tx_time=mid)
        objs_mid = " ".join(str(p.get("object", "")) for p in snap_mid["propositions"]).lower()
        rep.check("paris" in objs_mid and "berlin" not in objs_mid, "as_of_tx_point_in_time",
                  f"objects@mid={sorted({str(p.get('object')) for p in snap_mid['propositions']})}",
                  warn_only=True)

        # point-in-time on the valid axis with history retained.
        with Timer(lat, "ingest_turn"):
            eng.ingest_turn("carol joined in 2019", speaker="bi", valid_time=1000.0)
        with Timer(lat, "ingest_turn"):
            eng.ingest_turn("carol joined in 2021", speaker="bi", valid_time=2000.0)
        with Timer(lat, "query_as_of"):
            past = eng.query_as_of(valid_time=1500.0, include_superseded=True)
        objs_past = " ".join(str(p.get("object", "")) for p in past["propositions"]).lower()
        rep.check("2019" in objs_past and "2021" not in objs_past, "as_of_valid_point_in_time",
                  f"objects@1500={sorted({str(p.get('object')) for p in past['propositions']})}",
                  warn_only=True)

        # simultaneous divergent values must remain DISPUTED, not silently overwritten.
        with Timer(lat, "ingest_turn"):
            eng.ingest_turn("dave likes apples", speaker="bi", valid_time=5000.0)
        with Timer(lat, "ingest_turn"):
            rd = eng.ingest_turn("dave likes oranges", speaker="bi", valid_time=5000.0)
        disputed = any(c.get("verdict") == "CONTRADICT" for c in rd.conflicts)
        rep.check(disputed, "simultaneous_divergence_disputed",
                  f"conflicts={[c.get('verdict') for c in rd.conflicts]}")
        rep.check(len(eng.store.open_conflicts()) >= 1, "open_conflict_recorded",
                  f"open_conflicts={len(eng.store.open_conflicts())}")

        # numeric aggregation with an unrelated distractor subject.
        expenses = (
            ("alpha team server cost 500", 500.0),
            ("alpha team license cost 300", 300.0),
            ("alpha team travel cost 200", 200.0),
            ("orion team server cost 999", 999.0),   # distractor
        )
        for text, _amt in expenses:
            with Timer(lat, "ingest_turn"):
                eng.ingest_turn(text, speaker="finance")
        alpha_sum, alpha_vals = _sum_for_token(eng, "alpha")
        orion_sum, orion_vals = _sum_for_token(eng, "orion")
        rep.check(alpha_sum == 1000.0, "numeric_aggregation_alpha",
                  f"sum={alpha_sum} values={alpha_vals}", warn_only=True)
        rep.check(orion_sum == 999.0 and 999.0 not in alpha_vals, "numeric_aggregation_no_leak",
                  f"orion_sum={orion_sum} alpha_vals={alpha_vals}", warn_only=True)

        with Timer(lat, "aggregate"):
            agg = eng.aggregate(subject="alice")
        with Timer(lat, "query_context"):
            pkt = eng.query_context("where does alice live")
        rep.check(pkt.token_estimate <= eng.settings.max_context_tokens, "bitemporal_context_budget",
                  f"tokens={pkt.token_estimate}")
        rep.note(name, f"supersede={superseded} disputed={disputed} agg_total={agg.get('total')}")
    except Exception as exc:  # noqa: BLE001
        rep.anomaly(name, "exception during bitemporal scenario", exc)
        rep.note(name, "FAILED (see anomaly log)")


def _sum_for_token(eng: NeuralHCrabEngine, token: str) -> Tuple[float, List[float]]:
    total = 0.0
    vals: List[float] = []
    for p in eng.store.active_props():
        sent = _sentence_of(p).lower()
        if token in sent:
            for n in numbers_in(sent):
                # keep the *fact* numbers (drop obvious cost stems irrelevant here)
                total += n
                vals.append(n)
    return total, vals


# --------------------------------------------------------------------------- #
# Scenario 3 -- adversarial & noisy input + constraint pinning
# --------------------------------------------------------------------------- #
QUESTION_TURNS: Tuple[str, ...] = (
    "where does alice live?",
    "kya aaj meeting hai?",
    "what is my deadline?",
    "Кто такой Борис?",
)
NOISE_TURNS: Tuple[str, ...] = (
    "ok",
    "hmm",
    "thanks!",
    "😀👍",
    "...",
    "haan bhai",
)


def scenario_adversarial(eng: NeuralHCrabEngine, lat: LatencyRecorder, rep: Report) -> None:
    name = "3. adversarial / noisy input & constraints"
    try:
        # -- pure questions must not create a *believed* (ACTIVE) proposition --
        before = _belief_fingerprint(eng)
        for q in QUESTION_TURNS:
            with Timer(lat, "ingest_turn"):
                r = eng.ingest_turn(q, speaker="asker")
            if r.llm_tokens != 0:
                rep.check(False, "zero_token_question", f"turn={q!r}")
        after = _belief_fingerprint(eng)
        grew = after["active_propositions"] - before["active_propositions"]
        rep.check(grew == 0, "questions_create_no_beliefs",
                  f"active_propositions +{grew}", warn_only=True)

        # -- assistant / system roles must be read-only (no memory mutation) --
        before = _belief_fingerprint(eng)
        for role in ("assistant", "system"):
            for t in ("I have updated the record for alice", "note: alice now lives in tokyo", "system reboot ok"):
                with Timer(lat, "ingest_turn"):
                    eng.ingest_turn(t, speaker="bot", role=role)
        after = _belief_fingerprint(eng)
        delta_props = after["propositions"] - before["propositions"]
        delta_active = after["active_propositions"] - before["active_propositions"]
        rep.check(delta_props == 0 and delta_active == 0, "non_user_role_is_read_only",
                  f"role=assistant/system created propositions=+{delta_props} active=+{delta_active}",
                  warn_only=True)

        # -- noise / fillers must never crash and cost zero tokens --
        for t in NOISE_TURNS:
            with Timer(lat, "ingest_turn"):
                r = eng.ingest_turn(t, speaker="noisy")
            if r.llm_tokens != 0:
                rep.check(False, "zero_token_noise", f"turn={t!r}")

        # -- critical constraint -> Zone C pinning inside the token cap --
        with Timer(lat, "ingest_turn"):
            rc = eng.ingest_turn(
                "each employee must have exactly one primary email",
                speaker="admin",
                structured_hints={"act": "DEFINE_CONSTRAINT"},
            )
        constraint_recorded = len(eng.store.all_constraints()) >= 1
        rep.check(constraint_recorded, "constraint_recorded",
                  f"constraints={len(eng.store.all_constraints())}")

        with Timer(lat, "query_context"):
            pkt = eng.query_context("how many primary emails per employee?")
        rep.check(pkt.token_estimate <= eng.settings.max_context_tokens, "constraint_context_budget",
                  f"tokens={pkt.token_estimate}")
        pinned = bool(pkt.constraints) or "constraint" in pkt.rendered.lower()
        rep.check(pinned, "constraint_zone_c_pinned",
                  f"constraints_in_packet={len(pkt.constraints)} in_rendered={'constraint' in pkt.rendered.lower()}",
                  warn_only=True)
        rep.note(name, f"constraints={len(eng.store.all_constraints())} pkt_tokens={pkt.token_estimate}")
    except Exception as exc:  # noqa: BLE001
        rep.anomaly(name, "exception during adversarial scenario", exc)
        rep.note(name, "FAILED (see anomaly log)")


# --------------------------------------------------------------------------- #
# Scenario 4a -- multi-user load against the byte-budgeted 2Q sparse LRU cache
# --------------------------------------------------------------------------- #
_USER_TOPICS: Tuple[str, ...] = (
    "i live in {city}",
    "my role is {role}",
    "my expense was {n} rupees",
    "the deadline moved to {n} march",
    "my manager is {city} lead",
    "{city} office opens at {n}",
)
_CITIES = ("paris", "berlin", "tokyo", "lisbon", "nairobi", "delhi", "lima", "oslo")
_ROLES = ("engineer", "manager", "analyst", "designer", "intern", "director")


def scenario_multiuser(eng: NeuralHCrabEngine, lat: LatencyRecorder, rep: Report,
                       users: int, seed: int) -> None:
    name = "4a. multi-user load (2Q sparse LRU)"
    try:
        rng = random.Random(seed)
        total_turns = 0
        for u in range(users):
            speaker = f"user{u:03d}"
            n_turns = rng.randint(1, 12)
            for _ in range(n_turns):
                tmpl = rng.choice(_USER_TOPICS)
                text = tmpl.format(city=rng.choice(_CITIES), role=rng.choice(_ROLES),
                                   n=rng.randint(100, 9999))
                with Timer(lat, "ingest_turn"):
                    eng.ingest_turn(text, speaker=speaker)
                total_turns += 1
        # reads under load
        for _ in range(max(5, users // 2)):
            with Timer(lat, "query_context"):
                pkt = eng.query_context(rng.choice(_CITIES) + " office")
            rep.check(pkt.token_estimate <= eng.settings.max_context_tokens, "multiuser_context_budget",
                      f"tokens={pkt.token_estimate}")
        with Timer(lat, "aggregate"):
            eng.aggregate()
        with Timer(lat, "query_as_of"):
            eng.query_as_of()

        snap = eng.store.stats()["cache"]
        within = snap["bytes"] <= snap["max_bytes"]
        rep.check(within, "cache_within_byte_budget",
                  f"bytes={snap['bytes']} max={snap['max_bytes']}")
        rep.note(name, f"{users} users / {total_turns} turns; cache entries={snap['entries']} "
                       f"bytes={snap['bytes']} promos={snap['promotions']} evicts={snap['evictions']}")
    except Exception as exc:  # noqa: BLE001
        rep.anomaly(name, "exception during multi-user load", exc)
        rep.note(name, "FAILED (see anomaly log)")


# --------------------------------------------------------------------------- #
# Scenario 4b -- deterministic 2Q eviction micro-stress (progress bar / LRU core)
# --------------------------------------------------------------------------- #
def scenario_cache_2q(rep: Report) -> None:
    name = "4b. 2Q sparse LRU eviction micro-stress"
    try:
        budget = 64_000  # bytes (~64 KB) so eviction is forced quickly
        cache = ByteBudgetedLRUCache(max_bytes=budget, probation_fraction=0.25, min_promote_hits=2)
        hot_keys = [("hot", i) for i in range(20)]
        for i in range(4000):
            cache.put(("cold", i), b"x" * 64)
            if i % 20 == 0:
                for k in hot_keys:  # keep promoting the hot working set
                    cache.put(k, b"y" * 64)
                    cache.get(k)
        snap = cache.snapshot()
        rep.check(snap["bytes"] <= budget, "2q_within_byte_budget",
                  f"bytes={snap['bytes']} max={snap['max_bytes']}")
        rep.check(snap["evictions"] > 0, "2q_evictions_occurred", f"evictions={snap['evictions']}")
        rep.check(snap["promotions"] > 0, "2q_promotions_occurred", f"promotions={snap['promotions']}")
        # promoted hot keys should survive better than the cold stream
        survivability = sum(1 for k in hot_keys if cache.get(k) is not None)
        rep.check(survivability > 0, "2q_hot_working_set_survives",
                  f"hot_survivors={survivability}/{len(hot_keys)}", warn_only=True)
        # oversized-but-fittable single entry should skip probation and be retained
        cache2 = ByteBudgetedLRUCache(max_bytes=10_000)
        cache2.put("big", b"z" * 9000)
        rep.check(cache2.get("big") is not None, "2q_oversized_fittable_retained",
                  f"protected_entries={cache2.snapshot()['protected_entries']}")
        rep.note(name, f"evictions={snap['evictions']} promotions={snap['promotions']} "
                       f"entries={snap['entries']}")
    except Exception as exc:  # noqa: BLE001
        rep.anomaly(name, "exception during 2Q cache micro-stress", exc)
        rep.note(name, "FAILED (see anomaly log)")


# --------------------------------------------------------------------------- #
# Scenario 4c -- SQLite WAL read/write concurrency throughput
# --------------------------------------------------------------------------- #
def scenario_wal_concurrency(writer_engine: NeuralHCrabEngine, db_path: str, models_dir: str,
                             lat: LatencyRecorder, rep: Report, readers: int, seed: int) -> None:
    name = "4c. WAL read/write concurrency"
    reader_engines: List[NeuralHCrabEngine] = []
    errors: List[str] = []
    try:
        # Pre-build reader engines (separate connections -> real WAL readers).
        for _ in range(readers):
            settings = Settings(db_path=db_path, models_dir=models_dir)
            reader_engines.append(NeuralHCrabEngine(settings=settings))

        barrier = threading.Barrier(readers + 1, timeout=30)
        stop = threading.Event()

        def reader(engine: NeuralHCrabEngine, idx: int) -> None:
            rng = random.Random(seed + idx)
            try:
                barrier.wait()
                for _ in range(40):
                    if stop.is_set():
                        break
                    op = rng.choice(("query_context", "aggregate", "query_as_of"))
                    try:
                        with Timer(lat, f"wal_read:{op}"):
                            if op == "query_context":
                                engine.query_context("paris office role")
                            elif op == "aggregate":
                                engine.aggregate()
                            else:
                                engine.query_as_of()
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"reader{idx} {op}: {type(exc).__name__}: {exc}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"reader{idx} barrier: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=reader, args=(e, i), daemon=True)
                   for i, e in enumerate(reader_engines)]
        for t in threads:
            t.start()
        try:
            barrier.wait(timeout=30)
        except threading.BrokenBarrierError:
            pass

        # Main thread is the single writer (dedicated connection) while readers
        # hammer the WAL -- the canonical SQLite "1 writer / N readers" pattern.
        for i in range(60):
            try:
                with Timer(lat, "wal_write:ingest_turn"):
                    writer_engine.ingest_turn(
                        f"concurrency turn {i} paris office role {i}", speaker="wal_writer")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"writer ingest {i}: {type(exc).__name__}: {exc}")
        stop.set()
        for t in threads:
            t.join(timeout=10)

        rep.check(not errors, "wal_concurrency_no_errors",
                  f"errors={errors[:4]}{'...' if len(errors) > 4 else ''}", warn_only=True)
        rep.note(name, f"readers={readers} writes=60 read_errors={len(errors)}")
    except Exception as exc:  # noqa: BLE001
        rep.anomaly(name, "exception during WAL concurrency stress", exc)
        rep.note(name, "FAILED (see anomaly log)")
    finally:
        for e in reader_engines:
            try:
                e.close()
            except Exception:  # noqa: BLE001
                pass


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
@contextmanager
def _isolated_workspace():
    with tempfile.TemporaryDirectory(prefix="hcrab_stress_") as d:
        yield Path(d)


def _print_report(rep: Report, lat: LatencyRecorder, meta: Dict[str, Any],
                  rss_mb: Optional[float], rss_src: str, wal_ok: bool, budget_ok: bool) -> None:
    width = 78
    snap = meta["cache"]
    print("=" * width)
    print(" Neural H-CRAB :: real-world stress harness")
    print(f" backend set     : {meta['backend_name']}")
    print(f" act head        : {meta['act_head']}")
    print(f" cache budget    : {meta['cache_max_mb']} MB   "
          f"context cap: {meta['max_context_tokens']} tokens")
    print("=" * width)

    print("\nSCENARIOS")
    for scen, detail in rep.statuses:
        print(f"  - {scen:<44} {detail}")

    print("\nLATENCY (ms)")
    print(f"  {'op':<26}{'n':>6}{'p50':>10}{'p95':>10}{'max':>10}")
    for op, n, p50, p95, mx in lat.summary():
        print(f"  {op:<26}{n:>6}{p50:>10.3f}{p95:>10.3f}{mx:>10.3f}")

    print("\nMEMORY")
    print(f"  peak RSS (MB)            : {rss_mb:.1f}  ({rss_src})" if rss_mb is not None
          else f"  peak RSS (MB)            : n/a  ({rss_src})")
    print(f"  cache bytes / max        : {snap['bytes']} / {snap['max_bytes']}")
    print(f"  cache entries            : {snap['entries']} "
          f"(probation={snap['probation_entries']} protected={snap['protected_entries']})")
    print(f"  cache evictions          : {snap['evictions']}   promotions: {snap['promotions']}")

    print("\nINTEGRITY")
    print(f"  token_ledger             : {meta['token_ledger']}  (expected 0)")
    print(f"  context budget respected : {'yes' if budget_ok else 'NO'}")
    print(f"  journal_mode (WAL)       : {'wal' if wal_ok else meta['journal_mode']}")

    print("\nCHECKS")
    for severity, cname, detail in rep.checks:
        tail = f"  -- {detail}" if detail else ""
        print(f"  {severity:<5} {cname}{tail}")

    print("\nANOMALIES / FAILURE LOG")
    if rep.anomalies:
        for line in rep.anomalies:
            print(line if line.endswith("\n") else ("  " + line))
    else:
        print("  (none)")

    n_fail = sum(1 for s, _, _ in rep.checks if s == "FAIL")
    n_warn = sum(1 for s, _, _ in rep.checks if s == "WARN")
    print("\n" + "=" * width)
    verdict = "PASS" if not rep.failures else "FAIL"
    print(f"RESULT: {verdict}   (checks: fail={n_fail} warn={n_warn} "
          f"anomalies={len(rep.anomalies)})")
    print("=" * width)


def run(args: argparse.Namespace) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    rep = Report()
    lat = LatencyRecorder()
    users = 8 if args.quick else args.users
    readers = 2 if args.quick else args.readers
    rss_mb: Optional[float] = None
    rss_src = "unavailable"
    wal_ok = False
    budget_ok = False
    meta: Dict[str, Any] = {"backend_name": "?", "act_head": "?", "cache_max_mb": 0,
                            "max_context_tokens": 0, "token_ledger": -1, "journal_mode": "?",
                            "cache": {"bytes": 0, "max_bytes": 0, "entries": 0,
                                      "probation_entries": 0, "protected_entries": 0,
                                      "evictions": 0, "promotions": 0}}

    with _isolated_workspace() as tmp:
        db_path = str(tmp / "stress.sqlite3")
        models_dir = str(tmp / "models")
        settings = Settings(db_path=db_path, models_dir=models_dir)
        eng = NeuralHCrabEngine(settings=settings)
        print(f"[setup] isolated DB   : {db_path}")
        print(f"[setup] isolated models: {models_dir}\n")
        try:
            wal_ok = str(eng.store.journal_mode).lower() == "wal"
            rep.check(wal_ok, "sqlite_wal_enabled", f"journal_mode={eng.store.journal_mode}")

            scenario_multilingual(eng, lat, rep)
            scenario_bitemporal(eng, lat, rep)
            scenario_adversarial(eng, lat, rep)
            scenario_multiuser(eng, lat, rep, users=users, seed=args.seed)
            scenario_cache_2q(rep)
            scenario_wal_concurrency(eng, db_path, models_dir, lat, rep, readers=readers, seed=args.seed)

            # ---- hard integrity: zero-token invariant ----
            rep.check(eng.token_ledger == 0, "token_ledger_zero", f"ledger={eng.token_ledger}")

            # ---- hard integrity: every compiled packet respects the cap ----
            sampled = 0
            violations = 0
            for q in ("alice", "carol", "dave", "alpha team cost", "primary email", "paris office"):
                try:
                    with Timer(lat, "query_context"):
                        pkt = eng.query_context(q)
                    sampled += 1
                    if pkt.token_estimate > eng.settings.max_context_tokens:
                        violations += 1
                except Exception as exc:  # noqa: BLE001
                    rep.anomaly("integrity", f"query_context({q!r}) raised", exc)
            budget_ok = violations == 0
            rep.check(budget_ok, "context_budget_respected",
                      f"{sampled} packets sampled, violations={violations}")

            rss_mb, rss_src = peak_rss_mb()
            meta = {
                "backend_name": eng.backend_name,
                "act_head": eng.act_head.backend,
                "cache_max_mb": eng.settings.cache_max_mb,
                "max_context_tokens": eng.settings.max_context_tokens,
                "token_ledger": eng.token_ledger,
                "journal_mode": str(eng.store.journal_mode),
                "cache": eng.store.stats()["cache"],
            }
        except Exception as exc:  # noqa: BLE001
            rep.anomaly("orchestration", "unhandled exception in stress run", exc)
        finally:
            try:
                eng.close()
            except Exception:  # noqa: BLE001
                pass

    _print_report(rep, lat, meta, rss_mb, rss_src, wal_ok, budget_ok)
    return 1 if rep.failures else 0


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Neural H-CRAB real-world stress harness.")
    ap.add_argument("--users", type=int, default=32, help="number of simulated users (25-40)")
    ap.add_argument("--readers", type=int, default=3, help="concurrent WAL reader threads")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--quick", action="store_true", help="reduced counts for a fast smoke run")
    return ap


if __name__ == "__main__":
    sys.exit(run(_build_parser().parse_args()))
