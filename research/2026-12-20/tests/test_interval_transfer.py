import unittest

import numpy as np

from experiments import conditional_cuts as binary
from experiments.coarse import Problem
from experiments.interval_checks import cuts, inserted, scenarios
from experiments.interval_transfer import scan, solve, attained


class ConditionalTest(unittest.TestCase):
    def test_endpoints(self):
        a = [.8, .1]
        z = scan(a, [1., 1.], [.8, -.8], 0., 0., 1.)
        np.testing.assert_allclose(z.point, a[::-1])
        self.assertAlmostEqual(z.value, .7*1.6)
        x = scan(a, [1., 1.], [.8, -.8], .1, 0., 1.)
        np.testing.assert_allclose(x.point, a[::-1])
        self.assertAlmostEqual(x.value, .7*1.4)
        y = scan(a, [1., 1.], [.8, -.8], .9, 0., 1.)
        np.testing.assert_allclose(y.point, a)
        self.assertAlmostEqual(y.value, 0.)

    def test_no_sharing(self):
        a = [1., 3., 5., 7., 9.]
        b = np.ones(5)
        c = [2., 1., 0., -.5, -2.]
        z = scan(a, b, c, 1., 1., 8.)
        self.assertAlmostEqual(z.value, 0.)
        np.testing.assert_allclose(z.point, [1., 1., 5., 7., 8.])
        np.testing.assert_allclose(z.curve.issue(a, c, 1.), z.point)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            scan([1.], [0.], [.2], 1., 0., 1.)
        with self.assertRaises(ValueError):
            scan([1.], [1.], [.2], 1.01, 0., 1.)
        with self.assertRaises(ValueError):
            scan([1.], [1.], [.2], 0., 1., 1.)
        with self.assertRaises(ValueError):
            solve(Problem([0., 1.], [[1.]], [[.2, .3]]), [1.], 0.)

    def test_tiny_group(self):
        p = Problem([0., 1., 2., 3.], [[.5, 0., .5], [0., .5, 0.]], [.3, 1.4])
        x, v = solve(p, np.ones(3), .1)
        self.assertAlmostEqual(v, attained(p, x, .1).sum())

    def test_nonlattice_gap(self):
        game = binary.crossing()
        a, x, _ = binary.solve(game)
        b, y, _ = binary.solve(game, False)
        self.assertAlmostEqual(a, 2.)
        self.assertAlmostEqual(b, 1.)
        self.assertAlmostEqual(binary.solve(game, evaluate=x), 2.)
        self.assertGreaterEqual(binary.solve(game, evaluate=y)+1.e-8, 1.)

    def test_cut_equivalence(self):
        for variant in range(3):
            cuts(2050, variant, 4)

    def test_agreement(self):
        for n, kind in [(2, 0), (5, 1), (6, 2), (3, 3)]:
            scenarios(2052, n, kind, True)

    def test_no_feedback(self):
        z = scan([.2, .9, .4], [1., 1., 3.], [-.4, .4, 0.], .1, 0., 1.)
        y = z.curve.issue([.1, .2, .5], [.1, .15, .2], .1)
        self.assertAlmostEqual(y[1], float(z.curve.issue(.2, .15, .1)))
        inserted(2052, 32)
