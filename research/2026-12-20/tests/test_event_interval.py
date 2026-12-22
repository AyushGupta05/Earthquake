import unittest
from itertools import product

import numpy as np

from experiments.event_interval import Curves, MODES, select


def exhaustive(a, b, y, event, w, threshold, radius, mode):
    """Enumerate event labels, including both sides of the cutoff."""
    options = []
    for g in np.unique(event):
        ix = event == g
        c = y[ix][0]
        l, u = c-radius, c+radius
        # Endpoints, all changes of slope, cutoff and an excluded label.
        labels = np.unique(np.clip(np.r_[l, u, a[ix], b[ix], threshold], l, u))
        table = []
        for value in labels:
            use = (mode == "all" or (mode == "fixed" and c >= threshold)
                   or (mode == "moving" and value >= threshold))
            x = np.sum((abs(a[ix]-value)-abs(b[ix]-value))*w[ix])
            table.append((x, w[ix].sum()) if use else (0., 0.))
        options.append(table)
    score = -np.inf
    for z in product(*options):
        mass = sum(x[1] for x in z)
        if mass > 0.:
            score = max(score, sum(x[0] for x in z)/mass)
    return score


class EventChecks(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(257)
        for i in range(72):
            event = np.repeat([13, 9, 22], rng.integers(1, 7, 3))
            rng.shuffle(event)
            y = np.where(event == 13, 5., np.where(event == 9, 4.75, 5.25))
            a, b = rng.integers(13, 27, (2, len(y)))/4.
            w = rng.random(len(y))+.1
            c = Curves(a, b, y, event, 5., w)
            radius = [0., .25, .125, 1.][i % 4]
            for mode in MODES:
                correct = exhaustive(a, b, y, event, w, 5., radius, mode)
                obs = c.worst(radius, mode)
                self.assertAlmostEqual(obs.delta, correct, places=11)
                keep, labels = obs.included[c.inv], obs.labels[c.inv]
                self.assertTrue(np.max(abs(labels-y)) <= radius)
                if mode == "moving":
                    np.testing.assert_array_equal(labels >= 5., keep)
                diff = abs(a-labels)-abs(b-labels)
                self.assertAlmostEqual(np.average(diff[keep], weights=w[keep]), correct, places=11)

    def test_changes_sign_within_event(self):
        # Neither endpoint is optimal. The best common label is the reference kink.
        c = Curves([1., -1.], [0., 0.], [0., 0.], [1, 1], 0.)
        z = c.worst(2., "all")
        self.assertEqual(z.labels[0], 0.)
        self.assertEqual(z.delta, 1.)
        self.assertEqual(c.peaks([-2.], [-2.])[1][0], 0.)
        self.assertEqual(c.peaks([2.], [2.])[1][0], 0.)

    def test_common_label_is_stricter(self):
        c = Curves([1., -1.], [-1., 1.], [0., 0.], [4, 4], 0.)
        self.assertEqual(c.worst(1., "all").delta, 0.)

    def test_right_limit(self):
        c = Curves([5., 6.25], [4., 6.], [5., 6.], [1, 2], 5.)
        self.assertLess(c.worst(0., "moving").delta, 0.)
        self.assertGreater(c.worst(0., "moving", right=True).delta, 0.)
        self.assertEqual(c.radius("moving")["status"], "immediate")
        self.assertEqual(c.radius("fixed")["status"], "through_cap")

    def test_ordinary_and_high_radius(self):
        c = Curves([5.5], [5.75], [5.5], [1], 5.)
        for mode in MODES:
            bound = c.radius(mode)
            self.assertEqual(bound["status"], "bracketed")
            self.assertLessEqual(bound["left"], .125)
            self.assertGreaterEqual(bound["right"], .125)
            self.assertLessEqual(bound["right"]-bound["left"], 1.e-7)

    def test_decimal_boundary(self):
        value = float(np.float32(5.1))
        c = Curves([5., 6.], [5., 6.], [value, 6.], [1, 2], 5., decimal=10)
        z = c.worst(.1, "moving")
        self.assertEqual(z.forced, 2)
        self.assertTrue((z.labels >= 5.).all())
        self.assertEqual(c.radius("all")["status"], "through_cap")
        self.assertEqual(c.radius("moving")["status"], "nominal_fail")

    def test_negative_optional_can_raise_average(self):
        keep, v = select([-6., -1., -4.], [1., 1., 1.], [True, False, False])
        self.assertEqual(v, -3.5)
        np.testing.assert_array_equal(keep, [True, True, False])
        self.assertEqual(select([-1., -2.], [3., 4.], [False]*2)[1], -1./3.)

    def test_invalid_inputs(self):
        x, e = [1., 2.], [4, 4]
        with self.assertRaises(ValueError):
            Curves(x, x, x, e, 5.)
        with self.assertRaises(ValueError):
            Curves(x, x, x, [1, 2], 5., [0., 1.])
        c = Curves(x, x, x, [1, 2], 5.)
        with self.assertRaises(ValueError):
            c.worst(.1, "moving")
        with self.assertRaises(ValueError):
            c.peaks([1.], [4.], [2])
        with self.assertRaises(ValueError):
            c.peaks([1.], [0.], [0])
        with self.assertRaises(ValueError):
            c.radius("all", tolerance=0.)
        with self.assertRaises(ValueError):
            select([1.], [0.], [True])
