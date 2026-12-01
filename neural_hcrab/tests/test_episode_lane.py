"""Query-aware episodic lane: the verbatim turn holding the answer must reach the packet."""
import os
import tempfile
import unittest

from neural_hcrab.hcrab_core.engine import NeuralHCrabEngine
from neural_hcrab.omni.graph_hygiene import AdmissionGate

_T0 = 1683460000.0  # 2023-05-07 UTC


def _engine_with_noise(n_noise=40):
    e = NeuralHCrabEngine(db_path=os.path.join(tempfile.mkdtemp(), "t.db"))
    e.ingest_turn("My grandma is originally from Sweden and she bakes cardamom bread.",
                  speaker="Caroline", valid_time=_T0)
    for i in range(n_noise):  # newer chatter that recency alone would surface instead
        e.ingest_turn(f"Great to hear that, number {i}! Let's catch up again soon.",
                      speaker="Melanie", valid_time=_T0 + 3600 * (i + 1))
    return e


class EpisodeLane(unittest.TestCase):
    def test_old_relevant_turn_beats_recent_noise(self):
        e = _engine_with_noise()
        try:
            pkt = e.query_context("What country is Caroline's grandma from?")
            self.assertIn("Sweden", pkt.zone_c_episodic)  # the verbatim turn, not just the graph fact
        finally:
            e.close()

    def test_lane_disabled_falls_back_to_recency(self):
        e = _engine_with_noise()
        prior = e.settings.context_episode_ratio
        try:
            e.settings.context_episode_ratio = 0.0
            pkt = e.query_context("What country is Caroline's grandma from?")
            self.assertNotIn("Sweden", pkt.zone_c_episodic)  # only the 2 newest turns remain
        finally:
            e.settings.context_episode_ratio = prior  # settings are a shared singleton
            e.close()

    def test_budget_is_respected(self):
        e = _engine_with_noise()
        try:
            pkt = e.query_context("What country is Caroline's grandma from?", max_tokens=600)
            self.assertLessEqual(pkt.token_estimate, 600)
        finally:
            e.close()

    def test_episode_lines_use_the_event_date_not_ingest_time(self):
        e = _engine_with_noise(2)
        try:
            mem = e.query_context("Where is grandma from?").rendered
            self.assertIn("May 2023", mem)
        finally:
            e.close()


class RelationLessTriples(unittest.TestCase):
    def test_empty_predicate_is_rejected_even_with_an_object(self):
        d = AdmissionGate().admit_proposition(subject_surface="Wow", predicate_surface="",
                                              object_surface="Caroline", act="ASSERT", doc_count=0)
        self.assertFalse(d.admitted)
        self.assertEqual(d.reason, "no_relation")

    def test_no_raw_predicate_ids_in_the_packet(self):
        e = _engine_with_noise(3)
        try:
            e.ingest_turn("Wow, Caroline!", speaker="Melanie", valid_time=_T0 + 99999)
            self.assertNotIn("pred_", e.query_context("Caroline").rendered)
        finally:
            e.close()


if __name__ == "__main__":
    unittest.main()
