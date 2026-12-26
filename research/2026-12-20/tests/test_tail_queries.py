import unittest

import numpy as np

from experiments.paired_shortfall import Tail, worst
from experiments.tail_checks import discrete_cost, trial, line_values
from experiments.tail_complexity import pair_extremal, pure_extremal
from experiments.tail_edges import direct, compress, grid
from experiments.tail_inverse import pair_laws, pure_law
from experiments.tail_library import transcript


def law(x, w=None):
    return Tail.fit(x, np.ones(len(x)) if w is None else w)


class TestGrid(unittest.TestCase):
    def test_only_mixture_fails(self):
        a = [law([0]), law([1])]
        b = [law([0, 1], [99, 1]), law([0, 1], [95, 5])]
        finite = grid(a, .01, .05)
        value, upper, i = finite.interval([direct(b, z) for z in finite.points])
        self.assertAlmostEqual(value, .76)
        self.assertEqual(upper, value)
        np.testing.assert_allclose(finite.points[i], [19., 1.])

    def test_only_interior_mass_fails(self):
        a = [law([0, 2], [39, 1])]
        b = [law([0, .6, 3], [.95, .04, .01])]
        table = grid(a)
        exact, _, i = table.interval([direct(b, z) for z in table.points])
        self.assertAlmostEqual(exact, .44)
        self.assertAlmostEqual(table.points[i, 0], 40.)
        self.assertAlmostEqual(worst(a, b).value, exact)

    def test_degenerate(self):
        z = grid([law([0, 1])], 1., 1.)
        self.assertEqual(z.interval([1.]), (-.5, -.5, 0))
        with self.assertRaises(ValueError):
            z.interval([np.nan])
        with self.assertRaises(ValueError):
            grid([])
        with self.assertRaises(ValueError):
            grid([law([0])], tol=-1.)

    def test_exact_tolerance_tie(self):
        row = trial(467, False)
        self.assertLessEqual(row["bound"], row["tolerance"]+1.e-15)
        self.assertLess(row["discrepancy"], 1.e-12)

    def test_compression(self):
        x = np.array([0., .125, .5, .75, 1.])
        y = np.array([0., .3, .75, .75, .75])
        idx, gap = compress(x, y, .12)
        np.testing.assert_array_equal(idx, [0, 2, 4])
        self.assertAlmostEqual(gap, .1125)
        np.testing.assert_array_equal(compress(x, y, .1)[0], [0, 1, 2, 4])


class TestInverse(unittest.TestCase):
    def test_sparse_observation_requires_an_extra_kink(self):
        a, b = pair_laws([0., .125, 1.], [0., .5, 1.], .25)
        self.assertAlmostEqual(direct([a, b], [3., 1.]), 1.)
        # The chord in the second interval is a valid library. No single
        # pair can simultaneously attain even this extra concave sample.
        x = [0., .125, .5, 1.]
        y = [0., .5, .8, 1.]
        self.assertIsNone(pair_laws(x, y, .25))
        self.assertIsNone(pair_laws(x, y[::-1], 1.))

    def test_opposite_orientation(self):
        x = np.array([0., .2, .3, .6, 1.])
        for p in (1., .8, .2, .05):
            y = line_values(law([1]), law([0]), p, x)
            pair = pair_laws(x, y, p)
            self.assertIsNotNone(pair)
            np.testing.assert_allclose(line_values(*pair, p, x), y, atol=1.e-12)

    def test_floating_saturation(self):
        # First discovery of spurious rejection at u=b=1 under rounded tail averaging.
        self.assertLess(trial(154, True)["inverse"], 1.e-10)

    def test_nonmonotone_and_nonconcave(self):
        self.assertIsNone(pair_laws([0, .5, 1], [1., 0., 1.], .1))
        with self.assertRaises(ValueError):
            pair_laws([0, .5], [0, 1], .2)
        with self.assertRaises(ValueError):
            pure_law([1., 3.], [1., .9])
        with self.assertRaises(ValueError):
            pure_law([1., 3.], [0., 1.])
        with self.assertRaises(ValueError):
            pure_law([.7, 3.], [1., 1.])

    def test_pure(self):
        q = np.array([2., 3., 12.])
        f = np.array([.4, .5, .75])
        t = np.linspace(2, 12, 301)
        z = pure_law(q, f)
        np.testing.assert_allclose(z.mean(1./t), np.interp(t, q, f))


class TestLibrary(unittest.TestCase):
    def test_known_endpoints(self):
        a = [law([0]), law([1])]
        e = grid(a, .25, .25)
        x = np.eye(2)*4.
        lo, hi = transcript(e, x, [0., 1.], 1.)
        self.assertAlmostEqual(lo.maximum, 0.)
        self.assertAlmostEqual(hi.maximum, .75)
        for result in (lo, hi):
            self.assertAlmostEqual(result.maximum,
                                   max(worst(a, b, .25, .25).value for b in result.laws()))

    def test_no_queries(self):
        e = grid([law([.25])])
        lo, hi = transcript(e, np.empty((0, 1)), [], 1.)
        self.assertAlmostEqual(lo.maximum, -.75)
        self.assertAlmostEqual(hi.maximum, .25)

    def test_contradiction(self):
        e = grid([law([0., 1.])], .2, 1.)
        with self.assertRaises(ValueError):
            transcript(e, [[1.], [1.]], [.1, .9], 1.)
        with self.assertRaises(ValueError):
            transcript(e, [[1.], [2.]], [.1, .4], 1.)
        with self.assertRaises(ValueError):
            transcript(grid([law([0., 1.])], .2, 1., 1.), [[1.]], [1.], 1.)


class TestComplexity(unittest.TestCase):
    def test_one_and_two_chords(self):
        ex = pair_extremal(.5, 2)
        self.assertEqual(ex.kind, "split")
        self.assertAlmostEqual(ex.gap, 1.5-np.sqrt(2.))
        for p in (.01, .5, .99):
            self.assertAlmostEqual(pair_extremal(p, 1, 2.).gap, 2.*(1.-p))

    def test_extremal_partitions(self):
        for k in (1, 2, 3, 7, 11):
            for p in (.001, .01, .5, .99):
                ex = pair_extremal(p, k, 3.)
                x, c = ex.knots, ex.kinks
                y = line_values(*ex.laws, p, x)
                d = line_values(*ex.laws, p, c)-np.interp(c, x, y)
                np.testing.assert_allclose(d, ex.gap, atol=1.e-12)
                z = np.unique(np.r_[c, np.linspace(.01, .99, 80)])
                w = np.maximum(z, (1.-z)*p/(1.-p))
                self.assertAlmostEqual(discrete_cost(z, w, 0., 1., k), 3./ex.gap, places=6)
                ex = pure_extremal(p, 1., k)
                x, c = ex.knots, ex.kinks
                y = ex.laws[0].mean(1./x)
                gap = ex.laws[0].mean(1./c)-np.interp(c, x, y)
                np.testing.assert_allclose(gap, ex.gap, atol=1.e-12)

    def test_rejections(self):
        with self.assertRaises(ValueError):
            pair_extremal(1., 1)
        with self.assertRaises(ValueError):
            pair_extremal(.5, 0)
        with self.assertRaises(ValueError):
            pure_extremal(.5, .5, 3)


if __name__ == "__main__":
    unittest.main()
