import unittest

import numpy as np

from experiments.interval_tail_audit import weighted_tail, rows, mixtures
from experiments.label_panels import Panel, TARGET, REFS, read_panel
from experiments.paired_shortfall import Tail


def toy():
    y = np.array([6., 6., 4.5, 5., 4., 2.])
    event = np.array([1, 1, 3, 4, 5, 6])
    cluster = np.array([0, 0, 0, 1, 2, 3])
    rng = np.random.default_rng(43)
    bank = {k:y[:, None]+rng.normal(size=(len(y), 3)) for k in (*REFS, TARGET)}
    return Panel("test", "pilot", y, event, cluster, 6., bank)


class TestPanel(unittest.TestCase):
    def test_validation_and_replay(self):
        panel = toy()
        panel.validate()
        self.assertEqual(panel.precision, 10)
        scores = {}
        for info, a, b in panel.rows():
            d = abs(a-panel.y)-abs(b-panel.y)
            scores[info["reference"], info["seconds"]] = (d.mean(), d[:2].mean())
        panel.verify_scores(scores)
        panel.points["mix"][0, 0] += 3.
        with self.assertRaises(AssertionError):
            panel.verify_scores(scores)
        panel.y[0] += .01
        with self.assertRaises(AssertionError):
            panel.validate()
        with self.assertRaises(ValueError):
            read_panel("earlier", "full")

    def test_weights(self):
        for _, w in mixtures(toy().group):
            np.testing.assert_allclose(w.sum(axis=1), 1.)
            x = np.arange(w.shape[1], dtype=float)
            for v in w:
                for p in (.03, .39, .8, 1.):
                    self.assertAlmostEqual(weighted_tail(x, v, p), Tail.fit(x, v).mean(p))

    def test_sweep(self):
        records = list(rows(toy()))
        self.assertEqual(len(records), 36)
        self.assertEqual(sum(z["half_grid"] for z in records), 12)
        for z in records:
            self.assertLess(z["replay_error"], 1.e-9)
            self.assertLessEqual(z["delta"], z["independent"]+1.e-10)
