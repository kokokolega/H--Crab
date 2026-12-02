"""Benchmark harness: baselines, metrics and an end-to-end smoke run."""
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.adapters.baselines import BM25Adapter, RecencyAdapter
from benchmarks.datasets.schema import Conversation, Session, Turn
from benchmarks.metrics import answer_recall, bootstrap_ci, paired_diff, summarize


def _conv():
    turns = [
        Turn(speaker="A", text="My grandma is from Sweden and bakes bread.", session_id="s1", dia_id="D1:1", timestamp_raw="1 May"),
        Turn(speaker="B", text="I adopted a dog named Max last spring.", session_id="s1", dia_id="D1:2", timestamp_raw="1 May"),
        Turn(speaker="A", text="The weather is nice today.", session_id="s1", dia_id="D1:3", timestamp_raw="1 May"),
    ]
    return Conversation(conversation_id="c1", sessions=[Session("s1", None, "1 May", turns)], dataset="t")


class Baselines(unittest.TestCase):
    def test_bm25_puts_the_relevant_turn_in_context(self):
        a = BM25Adapter(max_context_tokens=200)
        a.reset("c1")
        a.ingest(_conv())
        mem = a.query("Where is grandma from?").memory
        self.assertIn("Sweden", mem)

    def test_budget_is_respected(self):
        a = BM25Adapter(max_context_tokens=30)
        a.reset("c1")
        a.ingest(_conv())
        self.assertLessEqual(a.query("grandma").context_tokens, 40)

    def test_recency_keeps_the_latest_turn(self):
        a = RecencyAdapter(max_context_tokens=60)
        a.reset("c1")
        a.ingest(_conv())
        self.assertIn("weather", a.query("anything").memory)


class Metrics(unittest.TestCase):
    def test_answer_recall(self):
        self.assertEqual(answer_recall("Sweden", "- grandma is from Sweden"), (True, 1.0))
        hit, rec = answer_recall("24 August 2023", "met on 24 August")
        self.assertFalse(hit)
        self.assertAlmostEqual(rec, 2 / 3, places=3)
        self.assertEqual(answer_recall("", "x"), (False, 0.0))

    def test_bootstrap_is_deterministic_and_bounded(self):
        vals = [1.0] * 6 + [0.0] * 4
        lo, hi = bootstrap_ci(vals)
        self.assertEqual((lo, hi), bootstrap_ci(vals))
        self.assertTrue(0.0 <= lo <= 0.6 <= hi <= 1.0)

    def test_paired_diff_flags_a_clear_win(self):
        a = [{"conversation_id": "c", "question_id": str(i), "correct": True} for i in range(30)]
        b = [{"conversation_id": "c", "question_id": str(i), "correct": False} for i in range(30)]
        d = paired_diff(a, b)
        self.assertEqual(d["diff"], 1.0)
        self.assertTrue(d["significant"])

    def test_summarize_by_category(self):
        recs = [{"correct": True, "f1": 1.0, "category": "temporal"},
                {"correct": False, "f1": 0.0, "category": "temporal"}]
        s = summarize(recs)
        self.assertEqual(s["by_category"]["temporal"]["n"], 2)
        self.assertEqual(s["accuracy"], 0.5)


class Preflight(unittest.TestCase):
    def test_failing_reader_stops_before_ingest(self):
        from benchmarks.run_benchmark import _hint, _preflight

        class _Boom:
            name = "boom"

            def answer(self, q, m):
                raise RuntimeError("reader provider HTTP 401: User not found")

        class _Judge:
            uses_llm = False
            name = "j"

        with self.assertRaises(SystemExit) as cm:
            _preflight(_Boom(), _Judge())
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("key", _hint("HTTP 401: User not found"))
        self.assertIn("LLM_MODEL", _hint("HTTP 404: model does not exist"))

    def test_stubs_are_skipped(self):
        from benchmarks.judge import Judge
        from benchmarks.readers import ExtractiveReader
        from benchmarks.run_benchmark import _preflight

        _preflight(ExtractiveReader(), Judge(prefer_llm=False))  # must not raise


class EndToEnd(unittest.TestCase):
    def test_cli_smoke_on_baselines(self):
        from benchmarks.run_benchmark import main

        with tempfile.TemporaryDirectory() as d:
            rc = main(["--dataset", "locomo", "--max-convs", "1", "--limit", "5",
                       "--systems", "bm25,recency", "--reader", "extractive",
                       "--judge", "deterministic", "--out", d])
            self.assertEqual(rc, 0)
            self.assertEqual(len((Path(d) / "records.jsonl").read_text().splitlines()), 10)
            self.assertIn("bm25", json.loads((Path(d) / "report.json").read_text())["systems"])


if __name__ == "__main__":
    unittest.main()
