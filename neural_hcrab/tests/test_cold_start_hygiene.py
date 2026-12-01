"""Cold-start hygiene: correction prefix stripping, df prior, subject repair."""
import os
import tempfile
import unittest

from neural_hcrab.hcrab_core.engine import NeuralHCrabEngine
from neural_hcrab.omni.df_prior import DfPrior
from neural_hcrab.omni.graph_hygiene import AdmissionGate, split_correction

_PRIOR = DfPrior({"the": 7.7, "what": 6.4, "in": 7.3, "is": 7.1, "am": 6.5, "region": 5.0})


def _engine():
    return NeuralHCrabEngine(db_path=os.path.join(tempfile.mkdtemp(), "t.db"))


class SplitCorrection(unittest.TestCase):
    def test_meta_prefix_stripped_even_when_head_says_correct(self):
        # Regression: an act-based CORRECT used to short-circuit the structural
        # split, so "Please" leaked into the proposition as its subject.
        ok, substance = split_correction("Please correct: the region is Virginia.", "CORRECT")
        self.assertTrue(ok)
        self.assertEqual(substance, "the region is Virginia.")

    def test_act_based_correction_without_prefix_keeps_whole_text(self):
        self.assertEqual(split_correction("The region is Virginia.", "CORRECT"),
                         (True, "The region is Virginia."))

    def test_plain_assertion_is_not_a_correction(self):
        self.assertFalse(split_correction("The region is Virginia.", "ASSERT")[0])


class ColdStartPrior(unittest.TestCase):
    def test_prior_rejects_function_words_when_cold(self):
        g = AdmissionGate(prior=_PRIOR)
        self.assertFalse(g.admit_entity("the", doc_count=0).admitted)
        self.assertFalse(g.admit_entity("What", doc_count=0).admitted)
        self.assertTrue(g.admit_entity("region", doc_count=0).admitted)

    def test_without_prior_behaviour_is_unchanged(self):
        self.assertTrue(AdmissionGate(prior=None).admit_entity("the", doc_count=0).admitted)

    def test_missing_prior_file_is_none(self):
        self.assertIsNone(DfPrior.load("/nonexistent/df_prior.json"))

    def test_repair_moves_leaked_noun_phrase_into_subject(self):
        g = AdmissionGate(prior=_PRIOR)
        self.assertEqual(g.repair_subject("The", "deployment region is", doc_count=0),
                         ("The deployment region", "is"))

    def test_repair_leaves_content_subject_and_unrepairable_alone(self):
        g = AdmissionGate(prior=_PRIOR)
        self.assertEqual(g.repair_subject("Alice", "lives in", doc_count=0), ("Alice", "lives in"))
        self.assertEqual(g.repair_subject("I", "am allergic to", doc_count=0), ("I", "am allergic to"))


class ColdStartEngine(unittest.TestCase):
    def test_explicit_correction_supersedes_on_first_turns(self):
        e = _engine()
        try:
            e.ingest_turn("The deployment region is Frankfurt.", valid_time=1000.0)
            e.ingest_turn("Please correct: the deployment region is Virginia.", valid_time=1001.0)
            zone_a = e.query_context("What is the deployment region?").zone_a_identity
            active = [ln for ln in zone_a.splitlines() if "state=ACTIVE" in ln]
            self.assertTrue(any("Virginia" in ln for ln in active), zone_a)
            self.assertFalse(any("Frankfurt" in ln for ln in active), zone_a)
        finally:
            e.close()

    def test_first_person_safety_fact_survives_cold_start(self):
        e = _engine()
        try:
            e.online_feedback({"op": "pin_safety", "term": "allergic"})
            r = e.ingest_turn("I am allergic to peanuts.", valid_time=1000.0)
            self.assertTrue(any(p.safety_pinned and p.nli_state == "ACTIVE" for p in r.propositions),
                            [(p.predicate_surface, p.nli_state) for p in r.propositions])
        finally:
            e.close()


if __name__ == "__main__":
    unittest.main()
