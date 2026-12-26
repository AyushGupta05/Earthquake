from fractions import Fraction as Q
import random
import unittest

import numpy as np

from experiments import continuum, miss_budget
from experiments.miss_examples import count, exact, example


def setUpModule():
    for mod in (continuum, miss_budget):
        if not mod.LIB.is_file() or mod.LIB.stat().st_mtime < mod.SOURCE.stat().st_mtime:
            mod.build()


class ReferenceAllowance(unittest.TestCase):
    def test_rational_instances(self):
        rng = random.Random(100193)
        for _ in range(300):
            rows = []
            for i in range(rng.randint(1, 9)):
                r = Q(rng.randint(-8, 22), 8)
                u = r+Q(rng.randint(0, 8), 8)
                y = rng.choice([r, u, Q(rng.randint(-6, 22), 8)])
                rows.append((r, u, y, Q(rng.randint(1, 13), rng.randint(1, 6)),
                             rng.choice([1, 2, 3, 6])))
            k = rng.choice([1, 2, 4, 5])
            eps = rng.choice([Q(0), Q(1, 20), Q(1, 4)])
            eta = rng.choice([Q(0), Q(1, 10), Q(1, 4), Q(1, 2), Q(1), Q(3, 2)])
            mode = rng.choice(["all", "row", "endpoints"])
            cuts, ans = exact(rows, eta, 1, k, eps, mode)
            paper = np.array(rows, float).T
            op, log = miss_budget.train(*paper, float(eta), 1., k, float(eps), mode)
            self.assertLessEqual(log["resets"], log["trims"])
            self.assertLessEqual(log["trims"], len(rows))
            np.testing.assert_allclose(op.predict(*paper[:2]), np.array(ans, float),
                                       rtol=0., atol=1.e-11)
            probe = np.linspace(-2., 4., 100)
            z = probe+1.
            s = 1.-1./k
            for x, t in cuts:
                z = np.minimum(z, np.maximum(float(x), probe+k*(float(t)+s*(probe-float(x)))))
            np.testing.assert_allclose(op.predict(probe, probe+1.), z, rtol=0., atol=1.e-11)

    def test_dormant_support_and_changed_baseline(self):
        # Dormant records still contribute missed decisions after other moves stop.
        inputs = ([0., 0.], [1., 0.], [0., .5], [1., 4.], [1, 4])
        for kind, eta, value in (("row", .249, 0.), ("row", .25, .5),
                                 ("all", .25, 0.), ("all", 1., .5)):
            op, _ = miss_budget.train(*inputs, eta, eps=0., kind=kind)
            self.assertEqual(op.predict([0.], [1.])[0], value)
        op, _ = miss_budget.train(*inputs, .25, eps=.05, kind="row")
        self.assertEqual(op.predict([0.], [1.])[0], 0.)

    def test_comparison_to_zero_allowance_and_monotonicity(self):
        gen = np.random.default_rng(529)
        for n in [10, 300, 5200]:
            r = gen.uniform(-.4, 4., n)
            u = r+gen.uniform(0., .95, n)
            y = r+gen.normal(.15, .4, n)
            w = gen.uniform(1., 15., n)
            size = gen.integers(1, 30, n)
            args = r, u, y, w, size
            probe = gen.uniform(-.6, 5., 380)
            prev = continuum.train(*args)[0].predict(probe, probe+1.)
            for eta in [0., .001, .005, .02, .1, .5, 5.]:
                op, _ = miss_budget.train(*args, eta)
                new = op.predict(probe, probe+1.)
                if not eta:
                    np.testing.assert_allclose(new, prev, rtol=0., atol=1.e-10)
                self.assertTrue((new >= prev-1.e-10).all())
                prev = new

    def test_quadratic_path(self):
        for m in [4, 7, 12, 17]:
            result = count(m)
            self.assertEqual(result["changes_lower_bound"], (m//2+1)*(m//4+1))
            rows, _, events = example(m, 25)
            self.assertLess(events[-1][0], .1)
            self.assertEqual(len(events), result["changes_lower_bound"])
            self.assertEqual(len(rows), 2*m+1)

    def test_input_validation(self):
        args = [0.], [1.], [1.], [1.], [1]
        for x in [-1., float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                miss_budget.train(*args, x)
        with self.assertRaises(ValueError):
            miss_budget.train(*args, .1, kind="bad")
