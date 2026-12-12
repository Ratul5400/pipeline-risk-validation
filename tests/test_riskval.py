import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import riskval as rv  # noqa: E402
from riskval import sample  # noqa: E402


class GainsCurveTests(unittest.TestCase):
    def setUp(self):
        self.score = [3.0, 2.0, 1.0]
        self.length = [1.0, 1.0, 2.0]
        self.events = [2.0, 1.0, 1.0]

    def test_curve_by_hand(self):
        curve = rv.gains_curve(self.score, self.events, self.length)
        np.testing.assert_allclose(curve.length_share, [0, 0.25, 0.5, 1.0])
        np.testing.assert_allclose(curve.event_share, [0, 0.5, 0.75, 1.0])
        self.assertAlmostEqual(curve.auc, 0.65625)
        self.assertAlmostEqual(curve.gini, 0.3125)
        self.assertAlmostEqual(curve.capture_at(0.25), 0.5)
        self.assertAlmostEqual(curve.capture_at(0.375), 0.625)

    def test_tied_scores_do_not_depend_on_input_order(self):
        a = rv.gains_curve([1, 1, 1, 0], [5, 0, 1, 0], [1, 1, 1, 1])
        b = rv.gains_curve([1, 1, 1, 0], [0, 1, 5, 0], [1, 1, 1, 1])
        np.testing.assert_allclose(a.event_share, b.event_share)
        self.assertEqual(len(a.length_share), 3)

    def test_splitting_a_segment_does_not_change_the_result(self):
        whole = rv.gains_curve(self.score, self.events, self.length)
        split = rv.gains_curve([3.0, 2.0, 1.0, 1.0, 1.0], [2.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.5, 0.5, 1.0])
        self.assertAlmostEqual(split.auc, whole.auc)
        self.assertAlmostEqual(split.capture_at(0.6), whole.capture_at(0.6))

    def test_constant_score_is_the_diagonal(self):
        curve = rv.gains_curve([7, 7, 7], [3, 0, 1], [1, 2, 3])
        self.assertAlmostEqual(curve.auc, 0.5)
        self.assertAlmostEqual(curve.capture_at(0.3), 0.3)

    def test_hindsight_ranking_scores_one(self):
        events = np.array([4.0, 0.0, 1.0, 2.0])
        length = np.array([1.0, 3.0, 2.0, 1.0])
        self.assertAlmostEqual(rv.normalized_gini(events / length, events, length), 1.0)
        self.assertLess(rv.normalized_gini(-(events / length), events, length), 0)

    def test_inputs_are_checked(self):
        with self.assertRaises(ValueError):
            rv.gains_curve([1, 2], [0, 0], [1, 1])            # no events
        with self.assertRaises(ValueError):
            rv.gains_curve([1, np.nan], [1, 0], [1, 1])       # unscored segment
        with self.assertRaises(ValueError):
            rv.gains_curve([1, 2], [1, 0], [1, 0])            # zero length
        with self.assertRaises(ValueError):
            rv.gains_curve([1, 2, 3], [1, 0], [1, 1])


class BandAndRankTests(unittest.TestCase):
    def test_rate_by_band(self):
        score = np.arange(10, 0, -1)
        length = np.ones(10)
        events = np.array([5, 4, 3, 3, 2, 1, 1, 1, 0, 0], dtype=float)
        bands = rv.rate_by_band(score, events, length, 5)
        self.assertEqual([b.events for b in bands], [9, 6, 3, 2, 0])
        self.assertEqual([b.length for b in bands], [2, 2, 2, 2, 2])
        self.assertAlmostEqual(bands[0].relative_rate, 4.5 / 2.0)
        self.assertEqual(bands[0].rank, 1)

    def test_spearman(self):
        self.assertAlmostEqual(rv.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(rv.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(rv.spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]), 0.8)
        self.assertAlmostEqual(rv.spearman([1, 2, 2, 3], [1, 2, 2, 3]), 1.0)
        with self.assertRaises(ValueError):
            rv.spearman([1, 1, 1], [1, 2, 3])

    def test_top_segments_and_overlap(self):
        length = np.array([1.0, 1.0, 1.0, 1.0, 6.0])
        a = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        np.testing.assert_array_equal(rv.top_segments(a, length, 0.2), [True, True, False, False, False])
        b = np.array([5.0, 1.0, 4.0, 2.0, 3.0])
        self.assertAlmostEqual(rv.top_overlap(a, b, length, 0.2), 1.0 / 3.0)
        self.assertAlmostEqual(rv.top_overlap(a, a, length, 0.2), 1.0)


class SyntheticNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = sample.synthetic_network()

    def test_known_ordering_is_recovered(self):
        n = self.net
        auc = {name: rv.gains_curve(getattr(n, name), n.leaks, n.length_mi).auc
               for name in ("random_score", "baseline_score", "augmented_score")}
        self.assertAlmostEqual(auc["random_score"], 0.5, delta=0.06)
        self.assertGreater(auc["baseline_score"], 0.55)
        self.assertGreater(auc["augmented_score"], auc["baseline_score"] + 0.05)
        rates = [b.rate for b in rv.rate_by_band(n.augmented_score, n.leaks, n.length_mi, 5)]
        self.assertGreater(rates[0], 3 * rates[-1])

    def test_bootstrap_detects_the_built_in_difference(self):
        n = self.net
        result = rv.bootstrap(n.baseline_score, n.leaks, n.length_mi, n.augmented_score,
                              metric="auc", blocks=n.route_id, n=400, seed=1)
        self.assertEqual(result.blocks, 40)
        self.assertGreater(result.difference_interval[0], 0)
        self.assertGreater(result.share_b_better, 0.975)
        self.assertTrue(result.a_interval[0] <= result.a <= result.a_interval[1])
        self.assertAlmostEqual(result.difference, result.b - result.a)

    def test_bootstrap_finds_nothing_between_two_random_scores(self):
        n = self.net
        other = np.random.default_rng(9).random(n.leaks.size)
        result = rv.bootstrap(n.random_score, n.leaks, n.length_mi, other, metric="capture@0.10",
                              blocks=n.route_id, n=400, seed=1)
        low, high = result.difference_interval
        self.assertTrue(low < 0 < high)

    def test_bootstrap_is_reproducible_and_blocks_widen_the_interval(self):
        n = self.net
        args = (n.augmented_score, n.leaks, n.length_mi)
        one = rv.bootstrap(*args, metric="auc", n=300, seed=4)
        two = rv.bootstrap(*args, metric="auc", n=300, seed=4)
        self.assertEqual(one.a_interval, two.a_interval)
        blocked = rv.bootstrap(*args, metric="auc", blocks=n.route_id, n=300, seed=4)
        width = lambda r: r.a_interval[1] - r.a_interval[0]  # noqa: E731
        self.assertGreater(width(blocked), width(one))

    def test_metric_names(self):
        with self.assertRaises(ValueError):
            rv.metric_function("accuracy")
        with self.assertRaises(ValueError):
            rv.metric_function("capture@1.5")


class HistoryTests(unittest.TestCase):
    def test_count_events_in_window(self):
        records = [("A", 2019), ("A", 2022), ("B", 2023), ("B", 2023), ("C", 2026)]
        np.testing.assert_array_equal(rv.count_events(["A", "B", "C"], records, (2021, 2025)), [1, 2, 0])
        with self.assertRaises(ValueError):
            rv.count_events(["A", "B"], [("Z", 2022)], (2021, 2025))
        with self.assertRaises(ValueError):
            rv.count_events(["A", "A"], [], (2021, 2025))

    def test_leakage_check(self):
        self.assertIsNone(rv.check_leakage(None, (2021, 2025)))
        self.assertIsNone(rv.check_leakage((2010, 2020), (2021, 2025)))
        self.assertIn("overlaps", rv.check_leakage((2010, 2021), (2021, 2025)))
        self.assertTrue(rv.windows_overlap((2000, 2030), (2021, 2025)))


class IOTests(unittest.TestCase):
    def test_read_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "segments.csv"
            path.write_text("segment_id,route_id,length_mi,score,leaks\nS1,R1,0.5,3.2,1\nS2,R1,1.5,1.1,0\n", encoding="utf-8")
            data = rv.read_segments_csv(path, ("length_mi", "score", "leaks"), ("segment_id", "route_id"))
            np.testing.assert_allclose(data["length_mi"], [0.5, 1.5])
            self.assertEqual(list(data["route_id"]), ["R1", "R1"])
            path.write_text("segment_id,length_mi,score,leaks\nS1,0.5,,1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rv.read_segments_csv(path, ("length_mi", "score", "leaks"))
            with self.assertRaises(ValueError):
                rv.read_segments_csv(path, ("length_mi", "risk"))


if __name__ == "__main__":
    unittest.main()
