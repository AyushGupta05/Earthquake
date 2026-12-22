import unittest
from fractions import Fraction

import numpy as np

from experiments.report_checks import (allocation_trial, batch_trial, coverage_trial, direct_lp,
                                        formula, grid_trial, simultaneous, support_error)
from experiments.report_grid import (approximate_batch, cell_error, cell_grid, cell_peak, coverage,
                                     first_batch, fixed_errors, fixed_grid, last_batch, values)


class ReportGrid(unittest.TestCase):
    def test_three_exact_witnesses(self):
        for b, e, peak, area in [([[1, 0]], [[0, 1]], 1., .25),
                                 ([[0, 1]], [[1, 0]], 1., .25),
                                 ([[0, 1], [1, 0]], [[0, 0]], .5, .25)]:
            out = coverage(b, e)
            self.assertEqual(out.delta, peak)
            self.assertEqual(out.uniform, area)
            self.assertAlmostEqual(out.designed*2.5, peak**2)
            self.assertAlmostEqual(out.alternative*2.5, peak**2)

    def test_finite_mesh_and_primal(self):
        w = Fraction(1, 16)
        b = np.array([[1., 0.], [0., 1.]])
        e = np.full((1, 2), float(Fraction(1, 2)-w))
        d = coverage(b, e)
        self.assertEqual(d.delta, w)
        self.assertEqual(d.uniform, w*w)
        self.assertEqual(simultaneous(b, e), w)
        self.assertEqual(d.delta**2, float((2*w)**2/4))
        rng = np.random.default_rng(229)
        for i in range(16):
            coverage_trial(rng, i)

    def test_optimal_designs_and_single_price(self):
        for n in (1, 2, 3, 4, 11, 16, 64):
            grid_trial(n, False)
            if n > 1:
                grid_trial(n, True)
        for x in (0., .1, .5, .75, 1.):
            self.assertEqual(fixed_errors([x]).max(), 1.)
        self.assertAlmostEqual(fixed_errors([.25, .75], .1, .8)[0], .2)
        self.assertAlmostEqual(fixed_errors([.25, .75], .1, .8)[2], 1./15)
        np.testing.assert_array_equal(fixed_grid(3, True), [0., .5, 1.])
        self.assertAlmostEqual(fixed_errors(fixed_grid(2)).max(), (np.sqrt(17.)-3.)/4)

    def test_adversary_interior_and_boundary(self):
        q = np.array([.2, .3, .74, .8])
        for t in (0., .1, .21, .37, .45, .5, .6, .76, .92, 1.):
            self.assertAlmostEqual(direct_lp(q, t), formula(q, t))
        p = np.r_[0., q, 1.]
        for z in (0., .13, .25, .53, .75, .99, 1.):
            for t in (.1, .23, .31, .46, .7, .79, .89):
                self.assertAlmostEqual(direct_lp(p, t, z), formula(p, t, z))

    def test_cell_extremes(self):
        for z in (0., 1.e-8, .01, .2, .4999999, .5, .6, .9, 1.-1.e-8, 1.):
            self.assertAlmostEqual(cell_error([0., 1.], z), z*(1.-z))
            for k in (1, 3, 15):
                grid = cell_grid(k, z)
                self.assertEqual(len(grid), k+2)
                peaks = [cell_peak(l, u, z)[1] for l, u in zip(grid, grid[1:])]
                self.assertLess(np.ptp(peaks), 1.e-12)
                self.assertLessEqual(max(peaks), 1./(4.+4.*k/np.log(2.)))
                np.testing.assert_allclose(grid, 1.-cell_grid(k, 1.-z)[::-1],
                                           atol=1.e-8, rtol=0.)

    def test_query_cost_and_ties(self):
        q = np.array([0., .25, 1.])
        p = np.array([[.25, .25]]*3)
        flat = last_batch(q, p, 7)
        self.assertEqual(flat.bound, 0.)
        self.assertEqual(flat.counts.sum(), 7)
        self.assertEqual(len(np.unique(np.r_[q, flat.new])), 10)
        sharp = last_batch([0., 1.], [[0., 1.], [1., 0.]], 0)
        self.assertEqual(sharp.bound, .5)
        near = approximate_batch(q, p, 7, .001)
        self.assertEqual(near.bound, .002)
        for n in (5, 7, 12, 20):
            x = first_batch(n)
            obj = np.stack([x**2, (1.-x)**2], axis=1)
            solve = last_batch(x, obj, n-len(x))
            self.assertEqual(len(x)+len(solve.new), n)
            self.assertLessEqual(np.ptp(solve.counts), 1)
            self.assertLessEqual(solve.bound, 2./n**2+1.e-12)

    def test_last_known_tie_at_price_one(self):
        q = np.linspace(0., 1., 11)
        p = np.array([[1./12., 0.]]*10+[[.25, 0.]])
        for first, pairs in [(q, p), (1.-q[::-1], p[::-1, ::-1])]:
            out = last_batch(first, pairs, 14)
            self.assertEqual(out.bound, 0.)
            self.assertEqual(len(np.unique(np.r_[first, out.new])), 25)
        almost = np.array([[0., 2./3.]]+[[0., 1./12.]]*8+[[.75, 0.]]*2)
        near = last_batch(q, almost, 16)
        self.assertLess(near.bound, 1.e-15)
        self.assertEqual(len(np.unique(np.r_[q, near.new])), 27)

    def test_reproducible_small_trials(self):
        rng = np.random.default_rng(231)
        for i in range(4):
            allocation_trial(rng, i)
            batch_trial(rng, i)
        self.assertEqual(support_error([[0., 1.], [1., 0.]], [[0., 0.]]), .5)
        self.assertEqual(values([[.5, .25]], [.5])[0, 0], .375)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fixed_grid(1, endpoints=True)
        for q in ([], [1., 0.], [0., .5, .5], [0., np.nan], [-.1, 1.]):
            with self.assertRaises(ValueError):
                fixed_errors(q)
        with self.assertRaises(ValueError):
            last_batch([0., 1.], [[1., 0.], [0., 1.]], 3)
        with self.assertRaises(ValueError):
            approximate_batch([0., 1.], [[1., 0.], [0., 1.]], 3, .5)
        with self.assertRaises(ValueError):
            cell_grid(-1, .3)
        with self.assertRaises(ValueError):
            cell_grid(2, 1.2)
        with self.assertRaises(ValueError):
            coverage([[1., 0.]], [[-1., 1.]])


if __name__ == "__main__":
    unittest.main()
