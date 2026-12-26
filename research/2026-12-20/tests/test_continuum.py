from fractions import Fraction as Q
from itertools import product
import random
import unittest

import numpy as np

from experiments.continuum import LIB, SOURCE, Profile, build, train
from experiments.continuum_oracle import first_bad, forecast, multipliers, solve


def setUpModule():
    if not LIB.is_file() or LIB.stat().st_mtime < SOURCE.stat().st_mtime:
        build()


def compare(test, rows, k, eps, kind):
    drops, exact = solve(rows, 1, k, eps, kind)
    arr = np.array(rows, float).T
    op, t = train(*arr, 1, k, float(eps), kind)
    test.assertLessEqual(t["resets"], t["trims"])
    test.assertLessEqual(t["trims"], len(rows))
    test.assertLessEqual(t["events"], 3*len(rows))
    np.testing.assert_allclose(op.predict(*arr[:2]), np.array(exact, float), rtol=0., atol=1.e-11)
    test.assertEqual(op.export(), Profile.restore(op.export()).export())
    # Compare also at inputs absent from the panel.
    r = np.linspace(-1., 2.8, 80)
    for d in (.125, .5, 1.):
        val = r+d
        for a, c in drops:
            s = 1.-1./k
            val = np.minimum(val, np.maximum(float(a), r+d*(float(c)+s*(r-float(a)))/(1.-d*s)))
        np.testing.assert_allclose(op.predict(r, r+d), val, rtol=0., atol=1.e-10)


class EveryThreshold(unittest.TestCase):
    def test_exact_signed_sweeps(self):
        rng = random.Random(1842)
        for _ in range(360):
            rows = []
            for i in range(rng.randint(1, 10)):
                r = Q(rng.randint(-5, 13), 8)
                u = r+Q(rng.randint(0, 8), 8)
                y = rng.choice([r, u, Q(rng.randint(-5, 20), 8)])
                rows.append((r, u, y, Q(rng.randint(1, 10), rng.randint(1, 4)),
                             rng.choice([1, 2, 3, 5, 8])))
            compare(self, rows, rng.choice([1, 2, 3, 5]),
                    rng.choice([Q(0), Q(1, 20), Q(1, 4), Q(1, 3)]),
                    rng.choice(["row", "endpoints", "all"]))

    def test_exact_dominance_over_grid_of_alternatives(self):
        # Enumerate reset locations and levels that need not occur at an event.
        cells = [Q(i, 4) for i in range(6)]
        panel = [(Q(0), Q(1), Q(1, 2), 1, 1), (Q(1, 4), Q(1), Q(1), 2, 2),
                 (Q(0), Q(3, 4), Q(0), 1, 3), (Q(1, 2), Q(3, 2), Q(3, 4), 2, 4)]
        eps = Q(1, 20)
        solution, ans = solve(panel, 1, 2, eps)
        compare(self, panel, 2, eps, "all")
        prices = list(multipliers([1, 2, 3, 4], "all"))
        self.assertIsNone(first_bad(panel, ans, eps, prices))
        probes = [(x, x+d) for x in cells for d in (Q(1), Q(1, 3))]
        maximum = [forecast(solution, Q(1, 2), r, u) for r, u in probes]
        feasible = 0
        for choices in product((None, Q(0), Q(1, 2)), repeat=len(cells)):
            drops = [(a, b) for a, b in zip(cells, choices) if b is not None]
            def pick(r, u):
                return forecast(drops, Q(1, 2), r, u)
            values = [pick(r, u) for r, u, *_ in panel]
            if first_bad(panel, values, eps, prices) is None:
                feasible += 1
                self.assertTrue(all(pick(*p) <= z for p, z in zip(probes, maximum)))
        self.assertGreater(feasible, 0)
        self.assertLess(feasible, 3**6)

    def test_right_reset_convention_and_recovery(self):
        op, stats = train([1., 2., 4.], [1.5, 2.5, 4.5], [0., 2., 5.], [1.]*3, [1]*3)
        self.assertEqual(stats["resets"], 2)
        np.testing.assert_array_equal(op.at, [1., 2.])
        np.testing.assert_array_equal(op.fraction([1., 1.5, 2., 4.]), [1., .25, .5, 1.])
        self.assertLess(op.fraction(np.nextafter(1., 2.)), 1.e-12)
        np.testing.assert_array_equal(op.predict([1., 2., 4.], [1.5, 2.5, 4.5]), [1., 2., 4.5])
        op, _ = train([1.], [2.], [1.], [1.], [1], 1., 1.)
        np.testing.assert_array_equal(op.predict([.75, 1., 2.], [1.25, 2., 3.]), [1., 1., 2.])

    def test_multipliers_and_coincidences(self):
        r, u, y = [0.]*3, [1.]*3, [1., 0., 1.]
        for kind in ("row", "endpoints", "all"):
            op, _ = train(r, u, y, [2., 5., 3.], [1, 2, 4], eps=0., kind=kind)
            np.testing.assert_array_equal(op.predict(r, u), r if kind == "all" else u)
        compare(self, [(0, 1, 0, 0, 5), (1, 1, 1, 1, 4)], 2, Q(1, 20), "row")

    def test_profile_geometry(self):
        rng = np.random.default_rng(8)
        p = Profile([-1., -.5, .3, .4, .9, 1.5], [.5, .7, .2, 0., .2, .44], 1., 2.)
        a = rng.uniform(-1., 3., 600)
        b = a+rng.random(len(a))
        ans = p.predict(a, b)
        ratio = rng.random(len(a))
        reduced = p.predict(ans+(a-ans)*ratio, ans+(b-ans)*ratio)
        np.testing.assert_allclose(ans, reduced, rtol=0., atol=1.e-13)
        change = np.maximum(abs(a[1:]-a[:-1]), abs(b[1:]-b[:-1]))
        self.assertTrue((abs(np.diff(ans)) <= 2*change+1.e-12).all())
        for z in np.r_[p.at, rng.uniform(-1., 3., 30)]:
            np.testing.assert_array_equal(ans >= z, a+(b-a)*p.fraction(z) >= z)

    def test_inputs(self):
        for a, q in (([1., 1.], [.1, .2]), ([1., 1.1], [.1, .25]), ([0.], [1.1])):
            with self.assertRaises(ValueError):
                Profile(a, q, 1., 2.)
        for factor in (-1., .2, 0.):
            with self.assertRaises(ValueError):
                train([1.], [1.1], [1.], [1.], [factor])
        with self.assertRaises(ValueError):
            train([1.], [2.1], [1.], [1.], [1])
        with self.assertRaises(ValueError):
            train([1.], [1.1], [1.], [1.], [1], eps=.5)
