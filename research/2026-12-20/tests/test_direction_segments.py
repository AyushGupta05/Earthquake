import unittest
import numpy as np

from experiments.direction_segments import PathLoss, envelope, support


class SegmentChecks(unittest.TestCase):

    def test_ties_and_flat_interval(self):
        y = np.array([0., 1.])
        b, a = np.zeros(2), np.full(2, 2.)
        bulk = PathLoss(y, b, a)
        tail = PathLoss(y[1:], b[1:], a[1:])
        self.assertEqual(bulk.rate, 0.)
        self.assertEqual(bulk.sublevel(0.), (0., .5))
        self.assertEqual(envelope(bulk, tail, 0., 0.)["improvement_pct"], 100.)
        self.assertIsNone(bulk.sublevel(-1.e-12))
        self.assertFalse(envelope(bulk, tail, -.01, 0.)["feasible"])

    def test_touching_strict_boundary(self):
        y = np.array([1., 2., 3.])
        b, a = np.zeros(3), np.full(3, 4.)
        whole = PathLoss(y, b, a)
        high = PathLoss(y[-1:], b[-1:], a[-1:])
        allowance = whole.cost.min()
        hit = envelope(whole, high, allowance, -1.)
        self.assertTrue(hit["positive"])
        self.assertEqual((hit["lo"], hit["hi"]), (.5, .5))
        self.assertFalse(envelope(whole, high, allowance, -2.)["positive"])

    def test_zero_direction_and_opposite_sides(self):
        y, b = np.array([-2., 1., 2., 5.]), np.array([-1., -1., 3., 4.])
        zero = PathLoss(y, b, b)
        self.assertEqual(zero.sublevel(0.), (0., 1.))
        self.assertFalse(envelope(zero, zero, 0., 0.)["positive"])
        bad = PathLoss(y, b, b + np.sign(b-y))
        self.assertEqual(bad.sublevel(0.), (0., 0.))
        self.assertFalse(envelope(bad, zero, 0., 0.)["positive"])

    def test_random_polygons_and_sublevels(self):
        rng = np.random.default_rng(278)
        steps = np.linspace(0., 1., 101)
        for _ in range(150):
            y, b, a = rng.integers(-6, 7, (3, 12)).astype(float)
            curve = PathLoss(y, b, a)
            risk = np.abs((1-steps[:,None])*b+steps[:,None]*a-y).mean(1) - np.abs(b-y).mean()
            np.testing.assert_allclose(curve.value(0.), 0., atol=1.e-13)
            np.testing.assert_allclose(np.interp(steps,curve.x,curve.cost),risk,atol=1.e-13)
            for cap in (-2.125, -.275, .015):
                space = curve.sublevel(cap)
                if space is None:
                    self.assertTrue((risk > cap-1.e-13).all())
                    continue
                lo, hi = space
                self.assertLessEqual(lo, hi)
                self.assertLessEqual(curve.direct(lo),cap+1.e-13)
                self.assertLessEqual(curve.direct(hi),cap+1.e-13)
                self.assertTrue((risk[(steps < lo) | (steps > hi)] >= cap-1.e-13).all())

    def test_block_removal(self):
        y = np.array([3., -1., 4., 3., 5., -5.])
        group = np.array([2,2,4,6,6,6])
        b, a = np.array([3.,0.,0.,0.,0.,0.]), np.arange(6.)-2
        result = support(y, group, y>=3., b, a)
        self.assertAlmostEqual(result["eff_high"], 16/6)
        direct = (np.abs(b+(a-b)*.01-y)-np.abs(b-y))/.01
        for field, select in (("worst_slope",y>-99), ("worst_slope_high",y>=3.)):
            self.assertAlmostEqual(result[field],max(direct[(group!=j)&select].mean()
                                                     for j in (2,4,6)))
        with self.assertRaises(ValueError):
            support(y, group, y>=5., b, a)

    def test_omission_rescues_a_failed_direction(self):
        # The first high record moves away. Both other records move toward the truth.
        y = np.array([2., 2., -2.])
        b, a = np.zeros(3), np.array([-3., 1., -1.])
        r = support(y, np.arange(3), y > 0, b, a)
        self.assertGreater(PathLoss(y,b,a).rate,0)
        self.assertEqual((r["omissions_pass"], r["omissions_fail"]), (1, 2))

    def test_invalid(self):
        for v in ([],[1.,np.inf],[np.nan]):
            with self.assertRaises(ValueError):
                PathLoss(*([np.asarray(v)]*3))
