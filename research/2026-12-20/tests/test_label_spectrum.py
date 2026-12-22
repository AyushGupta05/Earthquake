import unittest
from itertools import combinations_with_replacement

import numpy as np

from experiments.label_spectrum import Row, Directions, TailMixture, coupling, insertion, ranked


class TestSpectrum(unittest.TestCase):
    def test_exact_gap(self):
        mix = TailMixture([.01, .05], [1., 1.])
        x, y, q = coupling(.004, (.009, .01), (.048, .047), 5., 6.)
        r = Row(0., 0., 0., 6., .004, x, y, q)
        p = r.program(mix)
        self.assertAlmostEqual(p.value, .04)
        self.assertAlmostEqual(p.deterministic, -.01)
        self.assertAlmostEqual(p.positive_variation, .05)
        self.assertAlmostEqual(r.direct([0., 6.], [.002, .002], mix), p.value)
        self.assertLess(p.replay_error, 1.e-12)

    def test_small_program_by_direct_labels(self):
        h = TailMixture([.25, .6], [2., 1.])
        c = Row(.1, .2, -.4, .55, .4, [.15, .4], [.21, .3], [.3, .3])
        p = c.program(h)
        # Exhaust ordered allocations using the independently ranked losses.
        best = -np.inf
        for z in combinations_with_replacement(p.grid, len(p.path)-1):
            prob = -np.diff(np.r_[c.m, np.array(z)[::-1], 0.])
            best = max(best, c.direct(p.path[:, 2], prob, h))
        self.assertAlmostEqual(best, p.value)

    def test_inserting_atom(self):
        h = TailMixture([.1, .33, .75], [3., 1., 4.])
        x = np.array([0., 1., 1., .5])
        q = np.array([.05, .2, .1, .4])
        v = np.array([0., .25, .5, 1., 1.5])
        z = insertion(x, q, v, .25, h)
        manual = [ranked(np.r_[x, t], np.r_[q, .25], h) for t in v]
        np.testing.assert_allclose(z, manual, rtol=1.e-12)

    def test_single_tail(self):
        rng = np.random.default_rng(258)
        for k in range(70):
            q = rng.dirichlet(np.ones(6))
            a, b = rng.uniform(-2., 2., 2)
            x, y = rng.random((2, 5))
            l, u = sorted(rng.uniform(-2., 2., 2))
            loss = Directions(.7, 1.2, bool(k % 2))
            p = TailMixture([rng.uniform(.01, 1.)], [1.])
            c = Row(a, b, l, u, q[-1], x, y, q[:-1], loss)
            value = c.program(p)
            best, label = c.deterministic(p)
            self.assertAlmostEqual(value.value, best, places=10)
            self.assertAlmostEqual(best, c.direct([label], [c.m], p), places=10)

    def test_collapsed_and_alone(self):
        r = Row(1., 2., 2., 2., 1., [], [], [])
        for q in (r, Row(1., 2., 2., 3., 1., [], [], [])):
            v = q.program(TailMixture([.01, .8], [20., 1.]))
            self.assertAlmostEqual(v.value, 1.)
            self.assertAlmostEqual(v.deterministic, 1.)

    def test_defenses(self):
        with self.assertRaises(ValueError):
            Row(0., 0., 1., 0., .5, [1.], [0.], [.5])
        with self.assertRaises(ValueError):
            Directions(0., 1.)
        with self.assertRaises(ValueError):
            TailMixture([0., .05], [1., 1.])
        r = Row(0., 0., 0., 1., .5, [1.], [0.], [.5])
        with self.assertRaises(ValueError):
            r.direct([1.1], [.5], TailMixture([.1], [1.]))
        with self.assertRaises(TypeError):
            r.program(lambda p:p)
