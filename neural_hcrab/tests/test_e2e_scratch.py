"""End-to-end tests for Neural H-CRAB on isolated, throw-away databases.

Every test spins up its own temporary SQLite database + models directory, so the
suite is order-independent and never touches the real workspace state.

Coverage
--------
* zero-token invariant + hard context budget (<= 1500 tokens)
* bitemporal overwrites (SUPERSEDE), disputes (CONTRADICT), as-of queries on
  both the *valid-time* and the *transaction-time* axis
* aggregations, functional constraints, retraction / correction / merge feedback
* multilingual perception (no word lists), AST code parsing
* byte-budgeted sparse-LRU cache, WAL mode, durability across reopen

Run with::

    python -m unittest neural_hcrab.tests.test_e2e_scratch -v
    # or directly:
    python neural_hcrab/tests/test_e2e_scratch.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neural_hcrab import NeuralHCrabEngine  # noqa: E402
from neural_hcrab.config.settings import Settings, estimate_token_count  # noqa: E402
from neural_hcrab.hcrab_core.hypergraph import ByteBudgetedLRUCache  # noqa: E402
from neural_hcrab.hcrab_core.schemas import ACTS  # noqa: E402


@contextmanager
def scratch_engine(**kwargs) -> Iterator[NeuralHCrabEngine]:
    with tempfile.TemporaryDirectory(prefix="hcrab_test_") as d:
        eng = NeuralHCrabEngine(
            db_path=str(Path(d) / "t.sqlite3"),
            models_dir=str(Path(d) / "models"),
            **kwargs,
        )
        try:
            yield eng
        finally:
            eng.close()


def _prop_id(result, index: int = 0) -> str:
    return result.propositions[index].prop_id


# --------------------------------------------------------------------------- #
class TestConfigAndBudget(unittest.TestCase):
    def test_defaults_tuned_for_i5(self) -> None:
        s = Settings()
        self.assertEqual(s.cache_max_mb, 1024)
        self.assertEqual(s.max_context_tokens, 1500)
        self.assertEqual(s.sqlite_journal_mode.upper(), "WAL")

    def test_env_style_override(self) -> None:
        s = Settings.from_env(cache_max_mb=256, max_context_tokens=800)
        self.assertEqual(s.cache_max_mb, 256)
        self.assertEqual(s.max_context_tokens, 800)

    def test_token_estimator_is_conservative(self) -> None:
        self.assertEqual(estimate_token_count(""), 0)
        self.assertGreater(estimate_token_count("hello world"), 0)
        # space-less scripts cost ~1 per character
        self.assertGreaterEqual(estimate_token_count("会议在星期二"), 5)


# --------------------------------------------------------------------------- #
class TestZeroTokenAndBudget(unittest.TestCase):
    def test_zero_token_invariant_and_context_budget(self) -> None:
        with scratch_engine() as eng:
            for t in ("Alice lives in Paris.", "Bob works at Acme.",
                      "Alice lives in Berlin.", "Acme is in Frankfurt."):
                r = eng.ingest_turn(t, speaker="user")
                self.assertEqual(r.llm_tokens, 0)
            packet = eng.query_context("Where does Alice live?")
            self.assertLessEqual(packet.token_estimate, 1500)
            self.assertTrue(packet.rendered)
            # hard invariant: no external LLM token was ever consumed
            self.assertEqual(eng.token_ledger, 0)
            self.assertEqual(eng.stats()["token_ledger"], 0)

    def test_small_budget_is_respected(self) -> None:
        with scratch_engine() as eng:
            for t in ("Alice lives in Paris.", "Bob works at Acme.",
                      "Alice lives in Berlin.", "Acme is in Frankfurt.",
                      "Carol likes oranges.", "Dave drives a truck."):
                eng.ingest_turn(t)
            packet = eng.query_context("Tell me about Alice and Acme", max_tokens=40)
            self.assertLessEqual(packet.token_estimate, 40)

    def test_wal_mode_enabled(self) -> None:
        with scratch_engine() as eng:
            self.assertEqual(eng.store.journal_mode.lower(), "wal")
            self.assertEqual(eng.stats()["journal_mode"].lower(), "wal")

    def test_act_names_are_controlled_vocabulary(self) -> None:
        with scratch_engine() as eng:
            self.assertEqual(list(eng.act_head.act_names), list(ACTS))
            self.assertEqual(eng.backend_name.split(":")[-1], "384d")


# --------------------------------------------------------------------------- #
class TestBitemporal(unittest.TestCase):
    def test_overwrite_supersedes_old_value(self) -> None:
        with scratch_engine() as eng:
            r1 = eng.ingest_turn("Alice lives in Paris.")
            r2 = eng.ingest_turn("Alice lives in Berlin.")
            paris = eng.store.get_proposition(_prop_id(r1))
            self.assertIsNotNone(paris)
            self.assertEqual(paris.nli_state, "SUPERSEDED")
            self.assertIsNotNone(paris.valid_to)
            self.assertIsNotNone(paris.tx_to)
            self.assertTrue(any(c["verdict"] == "SUPERSEDE" for c in r2.conflicts))

            subj = r2.propositions[0].subject_id
            pred = r2.propositions[0].predicate_id
            active = eng.store.active_props(subj, pred)
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0].object_id, r2.propositions[0].object_id)

    def test_simultaneous_divergent_values_dispute(self) -> None:
        with scratch_engine() as eng:
            t = 1000.0
            r1 = eng.ingest_turn("Alice lives in Paris.", valid_time=t)
            r2 = eng.ingest_turn("Alice lives in Berlin.", valid_time=t)
            self.assertTrue(any(c["verdict"] == "CONTRADICT" for c in r2.conflicts))
            self.assertEqual(eng.store.get_proposition(_prop_id(r1)).nli_state, "DISPUTED")
            self.assertGreaterEqual(len(eng.store.open_conflicts()), 1)

    def test_as_of_valid_time(self) -> None:
        with scratch_engine() as eng:
            eng.ingest_turn("Alice lives in Paris.", valid_time=1000.0)
            eng.ingest_turn("Alice lives in Berlin.", valid_time=2000.0)

            past = eng.query_as_of(valid_time=1500.0, include_superseded=True)
            objs = [p["object"] for p in past["propositions"]]
            self.assertIn("Paris", objs)
            self.assertNotIn("Berlin", objs)

            future = eng.query_as_of(valid_time=2500.0, include_superseded=True)
            objs2 = [p["object"] for p in future["propositions"]]
            self.assertIn("Berlin", objs2)
            self.assertNotIn("Paris", objs2)

    def test_as_of_transaction_time(self) -> None:
        with scratch_engine() as eng:
            r1 = eng.ingest_turn("Alice lives in Paris.")
            r2 = eng.ingest_turn("Alice lives in Berlin.")
            mid = (r1.tx_time + r2.tx_time) / 2.0

            at_mid = eng.query_as_of(tx_time=mid)
            objs = [p["object"] for p in at_mid["propositions"]]
            self.assertIn("Paris", objs)
            self.assertNotIn("Berlin", objs)

            after = eng.query_as_of(tx_time=r2.tx_time + 0.001)
            objs2 = [p["object"] for p in after["propositions"]]
            self.assertIn("Berlin", objs2)
            self.assertNotIn("Paris", objs2)

    def test_aggregation_tracks_current_state(self) -> None:
        with scratch_engine() as eng:
            eng.ingest_turn("Alice lives in Paris.")
            a1 = eng.aggregate(subject="Alice")
            self.assertEqual(a1["total"], 1)
            self.assertIn("Paris", a1["groups"])

            eng.ingest_turn("Alice lives in Berlin.")
            a2 = eng.aggregate(subject="Alice")
            self.assertEqual(a2["total"], 1)
            self.assertIn("Berlin", a2["groups"])
            self.assertNotIn("Paris", a2["groups"])

    def test_aggregation_group_count(self) -> None:
        with scratch_engine() as eng:
            eng.ingest_turn("Carol likes apples.", valid_time=1000.0)
            eng.ingest_turn("Carol likes oranges.", valid_time=1000.0)
            agg = eng.aggregate(subject="Carol")
            # two simultaneous, divergent objects -> both retained as DISPUTED
            self.assertEqual(agg["total"], 2)
            self.assertEqual(sorted(agg["groups"].values()), [1, 1])


# --------------------------------------------------------------------------- #
class TestConstraintsAndFeedback(unittest.TestCase):
    def test_mark_functional_then_conflict(self) -> None:
        with scratch_engine() as eng:
            r1 = eng.ingest_turn("Alice lives in Paris.")
            fb = eng.online_feedback({"op": "mark_functional", "predicate_surface": "lives in"})
            self.assertTrue(fb["applied"])
            pred_id = r1.propositions[0].predicate_id
            self.assertTrue(eng.store.predicate_functional(pred_id))

            r2 = eng.ingest_turn("Alice lives in Berlin.")
            self.assertTrue(any(c["verdict"] == "CONTRADICT" for c in r2.conflicts))
            self.assertGreaterEqual(len(eng.store.open_conflicts()), 1)

    def test_define_constraint_hint_records_constraint(self) -> None:
        with scratch_engine() as eng:
            r = eng.ingest_turn("Alice lives in Paris.",
                                structured_hints={"act": "DEFINE_CONSTRAINT"})
            self.assertTrue(any("constraint" in n for n in r.notes))
            self.assertGreaterEqual(len(eng.store.all_constraints()), 1)

    def test_retract_prop(self) -> None:
        with scratch_engine() as eng:
            r = eng.ingest_turn("Alice lives in Paris.")
            prop = r.propositions[0]
            fb = eng.online_feedback({"op": "retract_prop", "prop_id": prop.prop_id})
            self.assertTrue(fb["applied"])
            self.assertEqual(eng.store.get_proposition(prop.prop_id).nli_state, "RETRACTED")
            self.assertEqual(eng.store.active_props(prop.subject_id, prop.predicate_id), [])

    def test_correct_object(self) -> None:
        with scratch_engine() as eng:
            r = eng.ingest_turn("Alice lives in Paris.")
            old = r.propositions[0]
            fb = eng.online_feedback({"op": "correct_object", "prop_id": old.prop_id, "object": "Berlin"})
            self.assertTrue(fb["applied"])
            self.assertEqual(eng.store.get_proposition(old.prop_id).nli_state, "SUPERSEDED")
            new = eng.store.get_proposition(fb["prop_id"])
            self.assertIsNotNone(new)
            self.assertEqual(new.object_literal, "Berlin")

    def test_merge_entities(self) -> None:
        with scratch_engine() as eng:
            r1 = eng.ingest_turn("Alice lives in Paris.")
            r2 = eng.ingest_turn("Bob works at Acme.")
            alice = r1.propositions[0].subject_id
            bob = r2.propositions[0].subject_id
            self.assertNotEqual(alice, bob)

            before = eng.store.conn.execute(
                "SELECT COUNT(*) c FROM propositions WHERE subject_id=?", (alice,)
            ).fetchone()["c"]
            fb = eng.online_feedback({"op": "merge_entities", "into": alice, "from": bob})
            self.assertTrue(fb["applied"])
            gone = eng.store.conn.execute(
                "SELECT COUNT(*) c FROM entities WHERE entity_id=?", (bob,)
            ).fetchone()["c"]
            self.assertEqual(gone, 0)
            after = eng.store.conn.execute(
                "SELECT COUNT(*) c FROM propositions WHERE subject_id=?", (alice,)
            ).fetchone()["c"]
            self.assertEqual(after, before + 1)

    def test_teach_act_adapts_and_persists(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hcrab_test_") as d:
            db, md = str(Path(d) / "t.sqlite3"), str(Path(d) / "models")
            eng = NeuralHCrabEngine(db_path=db, models_dir=md)
            try:
                fb = eng.online_feedback(
                    {"op": "teach_act", "text": "Is the meeting today?", "act": "QUESTION"}
                )
                self.assertTrue(fb["applied"])
                self.assertTrue((Path(md) / eng.settings.cognitive_act_head_lite).exists())
            finally:
                eng.close()
            # reopening must restore the trained head
            eng2 = NeuralHCrabEngine(db_path=db, models_dir=md)
            try:
                self.assertTrue(eng2.act_head.backend.startswith("linear-lite"))
            finally:
                eng2.close()


# --------------------------------------------------------------------------- #
class TestPerception(unittest.TestCase):
    def test_multilingual_entities_no_wordlists(self) -> None:
        samples = [
            "אליס גרה בפריז.",          # Hebrew
            "Алиса живёт в Париже.",    # Russian
            "爱丽丝住在巴黎。",          # Chinese
            "ஆலிஸ் பாரிஸில் வாழ்கிறார்.",  # Tamil
            "अमित दिल्ली में रहता है।",   # Hindi
            "Alice lives in Paris.",    # English
        ]
        with scratch_engine() as eng:
            for t in samples:
                r = eng.ingest_turn(t)
                self.assertGreaterEqual(len(r.entities), 1, f"no entities for {t!r}")
                for e in r.entities:
                    self.assertGreater(e.char_end, e.char_start)
                    self.assertTrue(e.canonical_id)
            self.assertEqual(eng.token_ledger, 0)

    def test_question_punctuation_drives_act(self) -> None:
        with scratch_engine() as eng:
            r = eng.ingest_turn("Where does Alice live?")
            self.assertEqual(r.acts[0]["act"], "QUESTION")

    def test_code_block_produces_ast_edge(self) -> None:
        text = "Here is the module:\n```python\ndef greet(name):\n    return hello(name)\n```"
        with scratch_engine() as eng:
            r = eng.ingest_turn(text)
            self.assertTrue(any(n.startswith("ast:") for n in r.notes))
            self.assertGreaterEqual(len(eng.store.all_edges(kinds=["code"])), 1)


# --------------------------------------------------------------------------- #
class TestStorage(unittest.TestCase):
    def test_byte_budgeted_sparse_lru(self) -> None:
        c = ByteBudgetedLRUCache(max_bytes=1000, probation_fraction=0.25, min_promote_hits=2)
        c.put("a", "x" * 100, nbytes=200)
        c.put("b", "y" * 100, nbytes=200)
        self.assertLessEqual(c.bytes, 1000)
        # probation segment cap (250 B) forces the oldest probation entry out
        self.assertIsNone(c.get("a"))
        self.assertEqual(c.get("b"), "y" * 100)

        # oversized-but-fittable entries skip probation and survive
        c2 = ByteBudgetedLRUCache(max_bytes=1000, probation_fraction=0.25, min_promote_hits=2)
        c2.put("big", "z", nbytes=600)
        self.assertEqual(c2.get("big"), "z")
        # an entry larger than the whole budget is never stored
        c2.put("too", "z", nbytes=2000)
        self.assertIsNone(c2.get("too"))

        # promotion on repeated access
        c3 = ByteBudgetedLRUCache(max_bytes=100000, probation_fraction=0.25, min_promote_hits=2)
        c3.put("k", "v", nbytes=100)
        c3.get("k")
        c3.get("k")
        self.assertGreaterEqual(c3.snapshot()["promotions"], 1)

    def test_durability_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hcrab_test_") as d:
            db, md = str(Path(d) / "t.sqlite3"), str(Path(d) / "models")
            e1 = NeuralHCrabEngine(db_path=db, models_dir=md)
            try:
                e1.ingest_turn("Alice lives in Paris.")
            finally:
                e1.close()
            e2 = NeuralHCrabEngine(db_path=db, models_dir=md)
            try:
                self.assertGreaterEqual(e2.store.stats()["propositions"], 1)
                self.assertEqual(e2.aggregate(subject="Alice")["total"], 1)
                packet = e2.query_context("Where does Alice live?")
                self.assertLessEqual(packet.token_estimate, 1500)
            finally:
                e2.close()

    def test_hyperedge_roundtrip(self) -> None:
        with scratch_engine() as eng:
            r = eng.ingest_turn("Alice lives in Paris.")
            self.assertGreaterEqual(len(r.edges), 1)
            edges = eng.store.all_edges()
            self.assertTrue(edges)
            for e in edges:
                self.assertTrue(e.edge_id)
                # members are loaded back from the join table
                self.assertIsInstance(e.member_ids, list)


if __name__ == "__main__":
    unittest.main(verbosity=2)
