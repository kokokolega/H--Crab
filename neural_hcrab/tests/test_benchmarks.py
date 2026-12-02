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
        self.assertIn("model name", _hint("HTTP 404: model does not exist"))
        self.assertIn("overloaded", _hint("HTTP 503: high demand"))

    def test_stubs_are_skipped(self):
        from benchmarks.judge import Judge
        from benchmarks.readers import ExtractiveReader
        from benchmarks.run_benchmark import _preflight

        _preflight(ExtractiveReader(), Judge(prefer_llm=False))  # must not raise


class _Provider:
    """Scripted local HTTP provider: pop one (status, body) per POST."""

    def __init__(self, script):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        outer = self
        self.script, self.hits = list(script), 0

        class H(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.hits += 1
                code, body = outer.script.pop(0) if outer.script else (200, {"choices": [{"message": {"content": "ok"}}]})
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):
                pass

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class Retry(unittest.TestCase):
    OK = (200, {"choices": [{"message": {"content": "CORRECT"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}})

    def _post(self, srv, **kw):
        from benchmarks.http import post_json

        slept = []
        out = post_json(srv.url + "/x", {"a": 1}, {"Content-Type": "application/json"}, timeout=5,
                        sleep=slept.append, **kw)
        return out, slept

    def test_retries_503_then_succeeds(self):
        srv = _Provider([(503, {"error": "high demand"}), (503, {"error": "high demand"}), self.OK])
        try:
            out, slept = self._post(srv)
            self.assertEqual(srv.hits, 3)
            self.assertEqual(len(slept), 2)
            self.assertIn("choices", out)
        finally:
            srv.close()

    def test_auth_errors_are_not_retried(self):
        srv = _Provider([(401, {"error": "User not found"})])
        try:
            with self.assertRaises(RuntimeError) as cm:
                self._post(srv)
            self.assertIn("HTTP 401", str(cm.exception))
            self.assertEqual(srv.hits, 1)
        finally:
            srv.close()

    def test_gives_up_after_retries(self):
        srv = _Provider([(503, {"error": "busy"})] * 10)
        try:
            with self.assertRaises(RuntimeError) as cm:
                self._post(srv, retries=2)
            self.assertIn("HTTP 503", str(cm.exception))
            self.assertEqual(srv.hits, 3)
        finally:
            srv.close()

    def test_judge_raises_instead_of_scoring_wrong_on_provider_failure(self):
        from benchmarks.datasets.schema import Question
        from benchmarks.judge import Judge

        srv = _Provider([(401, {"error": "bad key"})])
        try:
            j = Judge(prefer_llm=False)
            j.config = {"api_key": "k", "model": "m", "base_url": srv.url, "timeout": 5,
                        "referer": None, "title": None}
            q = Question(question_id="q", question="Q?", answer="blue", category="single-hop")
            with self.assertRaises(RuntimeError):
                j.grade(q, "blue")
        finally:
            srv.close()

    def test_judge_parses_a_good_verdict(self):
        from benchmarks.datasets.schema import Question
        from benchmarks.judge import Judge

        srv = _Provider([self.OK])
        try:
            j = Judge(prefer_llm=False)
            j.config = {"api_key": "k", "model": "m", "base_url": srv.url, "timeout": 5,
                        "referer": None, "title": None}
            q = Question(question_id="q", question="Q?", answer="blue", category="single-hop")
            self.assertTrue(j.grade(q, "blue").correct)
        finally:
            srv.close()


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
