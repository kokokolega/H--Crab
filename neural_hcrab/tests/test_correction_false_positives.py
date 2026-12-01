"""A short "prefix: clause" must only act as a correction when it restates an
existing fact. Otherwise it is an ordinary assertion and the prefix is kept."""
import os
import tempfile
import unittest

from neural_hcrab.hcrab_core.engine import NeuralHCrabEngine


def _engine():
    return NeuralHCrabEngine(db_path=os.path.join(tempfile.mkdtemp(), "t.db"))


def _facts(e):
    """Current (subject, predicate, object) triples as lowercase strings."""
    out = set()
    for p in e.store.active_props():
        obj = e._entity_surface(p.object_id) if p.object_id else (p.object_literal or "")
        out.add((e._entity_surface(p.subject_id).lower(), p.predicate_surface.lower(), str(obj).lower()))
    return out


def _run(turns):
    e = _engine()
    for i, t in enumerate(turns):
        e.ingest_turn(t, valid_time=1000.0 + i)
    return e


class PrefixIsNotAlwaysACorrection(unittest.TestCase):
    @unittest.expectedFailure
    def test_KNOWN_LIMIT_sibling_value_is_superseded(self):
        # Known limit, not fixed here. "Reminder: Alice speaks French." restates an
        # existing (subject, relation) with a different object -- structurally
        # identical to "Correction: Alice speaks French." Only the learned act
        # head (or a per-relation functional flag) can tell them apart, and on the
        # hash backend the head labels *every* turn CORRECT (even with no prefix).
        # Fix path: train the head on prefix cases; see docs in the PR notes.
        e = _run(["Alice speaks Spanish.", "Reminder: Alice speaks French."])
        try:
            objs = {o for (_s, _p, o) in _facts(e)}
            self.assertIn("spanish", objs, _facts(e))
            self.assertIn("french", objs, _facts(e))
        finally:
            e.close()

    def test_content_bearing_prefix_is_not_dropped_on_first_mention(self):
        e = _run(["In Berlin, Alice works at Acme."])
        try:
            sentences = " ".join(str(p.meta.get("sentence", "")) for p in e.store.active_props())
            self.assertIn("Berlin", sentences)
        finally:
            e.close()

    def test_prefix_with_no_matching_prior_fact_is_a_plain_assertion(self):
        e = _run(["Alice works at Initech.", "Note: Bob works at Acme."])
        try:
            self.assertTrue(any(o == "initech" for (_s, _p, o) in _facts(e)), _facts(e))
            self.assertTrue(any(o == "acme" for (_s, _p, o) in _facts(e)), _facts(e))
        finally:
            e.close()


class RealCorrectionsStillWork(unittest.TestCase):
    def test_correction_prefix_supersedes_matching_fact(self):
        e = _run(["Bob lives in Paris.", "Correction: Bob lives in Berlin."])
        try:
            objs = {o for (_s, _p, o) in _facts(e)}
            self.assertIn("berlin", objs, _facts(e))
            self.assertNotIn("paris", objs, _facts(e))
        finally:
            e.close()

    def test_please_correct_prefix_supersedes_matching_fact(self):
        e = _run(["The deployment region is Frankfurt.",
                  "Please correct: the deployment region is Virginia."])
        try:
            objs = {o for (_s, _p, o) in _facts(e)}
            self.assertIn("virginia", objs, _facts(e))
            self.assertNotIn("frankfurt", objs, _facts(e))
        finally:
            e.close()


if __name__ == "__main__":
    unittest.main()
