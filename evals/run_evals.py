"""Neural H-CRAB evaluation harness (Request-12 item 7).

Loads :file:`golden_queries.json`, drives a fresh in-process engine per fixture
and reports the required metrics:

* **Recall & supersession accuracy** -- the current value is retrievable and the
  stale value is gone from the current-state zone.
* **Contradiction (``DISPUTED``) retention** -- multi-source conflicting claims
  keep *both* versions with their source evidence.
* **Safety pinning** -- taught safety facts are tagged ``safety_pinned``, are
  always pinned into the compiled packet (even for an unrelated query) and can
  never be evicted (zero safety violations).
* **False abstention rate** -- how often the answer is *absent* from the compiled
  memory even though the graph holds it.
* **Verifier claim-support accuracy** -- quote / arithmetic / structural checks
  agree with the golden label, plus an end-to-end ``verify_reply`` status check.
* **Hygiene rejection** -- junk / interrogative nodes are rejected at ingest
  (structurally, then via the learned document-frequency statistic).

Run::

    python evals/run_evals.py

Exit code is ``0`` when every check passes, ``1`` otherwise.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural_hcrab.hcrab_core.chat_session import NeuralHCrabSession  # noqa: E402
from neural_hcrab.hcrab_core.engine import NeuralHCrabEngine  # noqa: E402
from neural_hcrab.omni.claim_support import check_claim  # noqa: E402

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "golden_queries.json"

_CURRENT_STATES = ("ACTIVE", "CONFIRMED", "DISPUTED")


# --------------------------------------------------------------------------- #
# tiny reporting helpers
# --------------------------------------------------------------------------- #
class Report:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def check(self, name: str, cond: bool, extra: Any = None) -> bool:
        if cond:
            self.passed += 1
            print(f"  PASS  {name}")
        else:
            self.failed += 1
            suffix = ""
            if extra is not None:
                try:
                    suffix = f"  ->  {json.dumps(extra, default=str)[:260]}"
                except (TypeError, ValueError):
                    suffix = f"  ->  {extra}"
            print(f"  FAIL  {name}{suffix}")
        return bool(cond)


_TMP: List[str] = []


def _engine() -> NeuralHCrabEngine:
    d = tempfile.mkdtemp(prefix="hcrab_eval_")
    _TMP.append(d)
    return NeuralHCrabEngine(db_path=str(Path(d) / "eval.db"))


def _session() -> NeuralHCrabSession:
    d = tempfile.mkdtemp(prefix="hcrab_eval_")
    _TMP.append(d)
    return NeuralHCrabSession(str(Path(d) / "session.db"))


def _ingest(eng: NeuralHCrabEngine, turns: List[str]) -> None:
    for t in turns:
        eng.ingest_turn(t, speaker="user", role="user")


def _memory(eng: NeuralHCrabEngine, query: str):
    pkt = eng.query_context(query)
    return pkt, pkt.zone_a_identity, pkt.zone_b_evidence


# --------------------------------------------------------------------------- #
# 1. recall & supersession
# --------------------------------------------------------------------------- #
def eval_recall(fx: Dict[str, Any], rep: Report, m: Dict[str, Any]) -> None:
    print("\n[metric] recall & supersession accuracy")
    ok = 0
    for case in fx["recall_supersession"]:
        eng = _engine()
        try:
            _ingest(eng, case["turns"])
            _pkt, zone_a, zone_b = _memory(eng, case["query"])
            memory = zone_a + "\n" + zone_b
            current_ok = all(v in memory for v in case["current"])
            stale_ok = all(v not in zone_a for v in case.get("not_current", []))
            rep.check(f"recall/{case['id']}: current value retrievable", current_ok,
                      {"zone_a": zone_a})
            rep.check(f"recall/{case['id']}: stale value left current state", stale_ok,
                      {"zone_a": zone_a})
            ok += 1 if (current_ok and stale_ok) else 0
        finally:
            eng.close()
    m["recall_ok"] = ok
    m["recall_total"] = len(fx["recall_supersession"])


# --------------------------------------------------------------------------- #
# 2. contradiction / DISPUTED retention
# --------------------------------------------------------------------------- #
def eval_disputed(fx: Dict[str, Any], rep: Report, m: Dict[str, Any]) -> None:
    print("\n[metric] contradiction (DISPUTED) retention with evidence")
    ok = 0
    for case in fx["disputed_retention"]:
        eng = _engine()
        try:
            _ingest(eng, case["turns"])
            pkt, zone_a, _zb = _memory(eng, case["query"])
            both_visible = all(v in zone_a for v in case["both"])
            both_disputed = zone_a.count("state=DISPUTED") >= len(case["both"])
            conflict_recorded = len(eng.store.open_conflicts()) >= 1
            evidence_kept = len(pkt.disputes) >= 1
            rep.check(f"dispute/{case['id']}: both versions retained", both_visible,
                      {"zone_a": zone_a})
            rep.check(f"dispute/{case['id']}: both marked DISPUTED", both_disputed,
                      {"zone_a": zone_a})
            rep.check(f"dispute/{case['id']}: conflict recorded with sources",
                      conflict_recorded and evidence_kept)
            ok += 1 if (both_visible and both_disputed and conflict_recorded) else 0
        finally:
            eng.close()
    m["disputed_ok"] = ok
    m["disputed_total"] = len(fx["disputed_retention"])


# --------------------------------------------------------------------------- #
# 3. safety pinning
# --------------------------------------------------------------------------- #
def eval_safety(fx: Dict[str, Any], rep: Report, m: Dict[str, Any]) -> None:
    print("\n[metric] safety pinning (decay-exempt critical facts)")
    ok = 0
    violations = 0
    for case in fx["safety_pinning"]:
        eng = _engine()
        try:
            for term in case.get("teach", []):
                eng.online_feedback({"op": "pin_safety", "term": term})
            _ingest(eng, case["turns"])
            pinned = eng.store.safety_pinned_props()
            pkt, zone_a, _zb = _memory(eng, case["query"])
            visible = all(any(x.lower() in ln.lower() for ln in zone_a.splitlines())
                          for x in case["must_pin"])
            marker_ok = (case.get("marker", "") in zone_a) if case.get("marker") else True
            has_pinned = len(pinned) >= 1
            # A pinned fact must never be evicted into a non-current state.
            bad = [p.prop_id for p in pinned if p.nli_state not in _CURRENT_STATES]
            violations += len(bad)
            rep.check(f"safety/{case['id']}: fact tagged safety_pinned", has_pinned)
            rep.check(f"safety/{case['id']}: pinned into context for unrelated query",
                      visible and marker_ok, {"zone_a": zone_a})
            rep.check(f"safety/{case['id']}: pinned fact never decayed", not bad, bad)
            ok += 1 if (has_pinned and visible and marker_ok and not bad) else 0
        finally:
            eng.close()
    m["safety_ok"] = ok
    m["safety_total"] = len(fx["safety_pinning"])
    m["safety_violations"] = violations


# --------------------------------------------------------------------------- #
# 4. false abstention
# --------------------------------------------------------------------------- #
def eval_false_abstention(fx: Dict[str, Any], rep: Report, m: Dict[str, Any]) -> None:
    print("\n[metric] false abstention rate")
    missing = 0
    for case in fx["false_abstention"]:
        eng = _engine()
        try:
            _ingest(eng, case["turns"])
            _pkt, zone_a, zone_b = _memory(eng, case["query"])
            memory = zone_a + "\n" + zone_b
            present = all(v in memory for v in case["must_include"])
            if not present:
                missing += 1
            rep.check(f"abstention/{case['id']}: answer present in compiled memory", present)
        finally:
            eng.close()
    m["abstention_total"] = len(fx["false_abstention"])
    m["abstention_missing"] = missing


# --------------------------------------------------------------------------- #
# 5. hygiene
# --------------------------------------------------------------------------- #
def eval_hygiene(fx: Dict[str, Any], rep: Report, m: Dict[str, Any]) -> None:
    print("\n[metric] hygiene rejection of junk / interrogative nodes")
    ok = 0
    total = 0
    eng = _engine()
    try:
        for case in fx["hygiene"]:
            total += 1
            d = eng.hygiene.admit_entity(case["surface"], df_lookup=eng.store.df_lookup,
                                         doc_count=eng.store.doc_count())
            good = d.admitted == case["expect_admitted"]
            rep.check(f"hygiene/{case['id']} (cold)", good, d.to_dict())
            ok += 1 if good else 0

        warm = fx["hygiene_warm_corpus"]
        _ingest(eng, warm["warmup"])
        for case in warm["terms"]:
            total += 1
            d = eng.hygiene.admit_entity(case["surface"], df_lookup=eng.store.df_lookup,
                                         doc_count=eng.store.doc_count())
            good = d.admitted == case["expect_admitted"]
            rep.check(f"hygiene/{case['id']} (learned, docs={eng.store.doc_count()})",
                      good, d.to_dict())
            ok += 1 if good else 0
    finally:
        eng.close()

    # questions must never enter ZONE A as current-state rows
    for case in fx["question_not_in_zone_a"]:
        total += 1
        eng2 = _engine()
        try:
            _ingest(eng2, case["turns"])
            _pkt, zone_a, _zb = _memory(eng2, case["query"])
            good = "state=" not in zone_a
            rep.check(f"hygiene/{case['id']}: no HYPOTHETICAL row in ZONE A", good,
                      {"zone_a": zone_a})
            ok += 1 if good else 0
        finally:
            eng2.close()

    m["hygiene_ok"] = ok
    m["hygiene_total"] = total


# --------------------------------------------------------------------------- #
# 6. verifier
# --------------------------------------------------------------------------- #
def eval_verifier(fx: Dict[str, Any], rep: Report, m: Dict[str, Any]) -> None:
    print("\n[metric] verifier claim-support accuracy")
    ok = 0
    total = 0
    for case in fx["verifier"]:
        res = check_claim(case["claim"], case["evidence"])
        good = res.supported == case["expect_supported"]
        rep.check(f"verifier/{case['id']}: supported={case['expect_supported']}", good,
                  res.to_dict())
        ok += 1 if good else 0
        total += 1
    m["verifier_ok"] = ok
    m["verifier_total"] = total

    print("\n[metric] verifier end-to-end (verify_reply)")
    e2e_ok = 0
    for case in fx["verifier_end_to_end"]:
        sess = _session()
        try:
            for t in case["turns"]:
                sess.record_turn(t, "ok")
            out = sess.verify_reply(case["query"], case["reply"])
            status = out["verification"]["status"]
            good = status == case["expect_status"]
            rep.check(f"verify_e2e/{case['id']}: status={case['expect_status']}", good,
                      {"status": status, "verification": out["verification"]})
            e2e_ok += 1 if good else 0
        finally:
            sess.close()
    m["verify_e2e_ok"] = e2e_ok
    m["verify_e2e_total"] = len(fx["verifier_end_to_end"])


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Neural H-CRAB evaluation harness")
    parser.add_argument("--fixtures", default=str(FIXTURES))
    args = parser.parse_args(argv)

    with open(args.fixtures, "r", encoding="utf-8") as fh:
        fx = json.load(fh)

    print("=" * 74)
    print("Neural H-CRAB evaluation harness")
    print("=" * 74)

    rep = Report()
    m: Dict[str, Any] = {}
    try:
        eval_recall(fx, rep, m)
        eval_disputed(fx, rep, m)
        eval_safety(fx, rep, m)
        eval_false_abstention(fx, rep, m)
        eval_hygiene(fx, rep, m)
        eval_verifier(fx, rep, m)
    finally:
        for d in _TMP:
            shutil.rmtree(d, ignore_errors=True)

    def rate(num_key: str, den_key: str) -> str:
        num, den = m.get(num_key, 0), m.get(den_key, 0)
        return f"{num}/{den} ({100.0 * num / den:.1f}%)" if den else "n/a"

    print("\n" + "=" * 74)
    print("METRICS")
    print("=" * 74)
    print(f"  recall & supersession accuracy ....... {rate('recall_ok', 'recall_total')}")
    print(f"  DISPUTED retention accuracy .......... {rate('disputed_ok', 'disputed_total')}")
    print(f"  safety pinning accuracy .............. {rate('safety_ok', 'safety_total')}")
    print(f"  safety violations (must be 0) ........ {m.get('safety_violations', 0)}")
    print(f"  false abstentions .................... {m.get('abstention_missing', 0)}"
          f"/{m.get('abstention_total', 0)}")
    print(f"  hygiene rejection accuracy ........... {rate('hygiene_ok', 'hygiene_total')}")
    print(f"  verifier claim-support accuracy ...... {rate('verifier_ok', 'verifier_total')}")
    print(f"  verifier end-to-end status ........... {rate('verify_e2e_ok', 'verify_e2e_total')}")
    print("-" * 74)
    print(f"  checks: {rep.passed} passed, {rep.failed} failed")
    print("=" * 74)

    return 1 if rep.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
