"""Dense (embedding) side of the episode lane: storage, backfill, fusion, default-off."""
import os
import tempfile
import unittest

from neural_hcrab.config.settings import get_settings
from neural_hcrab.hcrab_core.engine import NeuralHCrabEngine

_T0 = 1683460000.0
_Q = "Which pets are being adopting? Want dogs."


def _engine(weight, n_noise=25):
    st = get_settings()
    prior = st.context_episode_dense_weight
    st.context_episode_dense_weight = weight
    e = NeuralHCrabEngine(db_path=os.path.join(tempfile.mkdtemp(), "t.db"))
    e.ingest_turn("I adopted a dog named Max last spring.", speaker="Caroline", valid_time=_T0)
    for i in range(n_noise):
        e.ingest_turn(f"Great to hear that, number {i}! Let's catch up again soon.",
                      speaker="Melanie", valid_time=_T0 + 3600 * (i + 1))
    return e, prior


class DenseEpisodeLane(unittest.TestCase):
    def test_default_is_off(self):
        self.assertEqual(get_settings().context_episode_dense_weight, 0.0)

    def test_dense_finds_a_morphological_variant_bm25_misses(self):
        e, prior = _engine(1.0)
        try:
            self.assertIn("Max", e.query_context(_Q).zone_c_episodic)
            get_settings().context_episode_dense_weight = 0.0
            self.assertNotIn("Max", e.query_context(_Q).zone_c_episodic)  # BM25-only cannot match it
        finally:
            get_settings().context_episode_dense_weight = prior
            e.close()

    def test_vectors_are_stored_at_ingest_when_enabled(self):
        e, prior = _engine(1.0, n_noise=4)
        try:
            n = e.store.episode_count() if hasattr(e.store, "episode_count") else 5
            self.assertEqual(len(e.store.get_episode_vectors(e.backend.dim)), n)
        finally:
            get_settings().context_episode_dense_weight = prior
            e.close()

    def test_nothing_is_stored_when_disabled_and_backfill_fills_gaps(self):
        e, prior = _engine(0.0, n_noise=4)
        try:
            self.assertEqual(len(e.store.get_episode_vectors(e.backend.dim)), 0)
            get_settings().context_episode_dense_weight = 1.0
            e.query_context(_Q)  # legacy DB: the compiler backfills missing vectors lazily
            self.assertEqual(len(e.store.get_episode_vectors(e.backend.dim)), 5)
        finally:
            get_settings().context_episode_dense_weight = prior
            e.close()

    def test_wrong_dimension_vectors_are_ignored(self):
        e, prior = _engine(0.0, n_noise=2)
        try:
            e.store.put_episode_vectors([("legacy", [0.1, 0.2, 0.3])])
            self.assertEqual(e.store.get_episode_vectors(e.backend.dim), {})
            self.assertEqual(list(e.store.get_episode_vectors(3)), ["legacy"])
        finally:
            get_settings().context_episode_dense_weight = prior
            e.close()


if __name__ == "__main__":
    unittest.main()
