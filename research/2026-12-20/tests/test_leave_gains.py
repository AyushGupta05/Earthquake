import unittest

import numpy as np

from experiments.leave_gains import Panel, mask_data, NAMES
from experiments.predictable_gains import ODDS
from experiments.projection import UniformBins


class LeaveGains(unittest.TestCase):
    def test_zero_support_ties_and_integrals(self):
        q = np.array([[1., 1.+1.e-12, 1., 2., 0., .9999999999999],
                      [2., 2.-1.e-11, 6., 1., 2., 5.],
                      [1.2, 1.19999999, 1.20000001, 1.2, 1., 1.4]])
        f = UniformBins([[1., 1., 0.], [1., 0., 0.], [0., 1., 0.]], lower=0., width=1.)
        y = np.array([1., 2., 1.21])
        design = Panel.from_bins(f, q, y, 1.2)
        np.testing.assert_allclose(design.observed[0], [0., .5, 0., 0., 0.])
        np.testing.assert_allclose(design.supplied[0, 0], [.5, .5, .25, .25, .5], atol=1.e-11)
        np.testing.assert_allclose(design.supplied[0, 1], [.4, .2, .24, 0., 0.], atol=1.e-11)
        np.testing.assert_allclose(design.supplied[1, 1], 0.)
        np.testing.assert_allclose(design.supplied[2, 1], [0., .799999995, .4, 0., .7],
                                   atol=1.e-10)
        data, info = design.apply(q, y, 1.2, np.array([2, 1, 2]), np.array([3., 2., 5.]), 175)
        self.assertEqual(set(data), set(NAMES))
        self.assertEqual(info[1]["tests"], 66)
        self.assertTrue(all((v[:, 0] == 0.).all() for v in data.values()))

    def test_literal_odds_and_control(self):
        rng = np.random.default_rng(179)
        n = 53
        f = UniformBins(rng.uniform(size=(n, 30)), lower=-1., width=.2)
        y = rng.normal(size=n)+2.
        q = rng.uniform(-1., 5., size=(n, 7))
        q[:, 2] = q[:, 0]
        groups = rng.permutation(n)//3
        w = rng.uniform(size=n)+.1
        panel = Panel.from_bins(f, q, y, 2.)
        previous, _ = panel.baseline.apply(q, y, 2., groups, w, 179)
        scores, _ = panel.apply(q, y, 2., groups, w, 179)
        np.testing.assert_allclose(scores["P172"], previous["main"], atol=1.e-12)
        e = mask_data(panel.observed, panel.supplied[:, 1], y >= 2., panel.prior.tail,
                      groups, w, True)
        self.assertEqual(e.shape, (18, 78))
        for i in (0, 7, 17):
            for j, gamma in enumerate(ODDS):
                for k in (1, 2, 3):
                    # Independent evaluation of the positive-sign bet.
                    d = np.abs(q[:, k]-q[:, 0])
                    g = np.abs(q[:, 0]-y)-np.abs(q[:, k]-y)
                    h = panel.prior.expected[:, 1, k]
                    u = (y >= 2.)*(1.+g/np.where(d > 0., d, 1.))*.5
                    p = (panel.prior.tail+h/np.where(d > 0., d, 1.))*.5
                    ratio = (1.+(gamma-1.)*u)/(1.+(gamma-1.)*p)
                    log = sum(np.log(np.average(ratio[groups == m], weights=w[groups == m]))
                              for m in np.unique(groups) if i != m)
                    self.assertAlmostEqual(e[i, 12*j+k-1], log, places=10)

    def test_constant_menu_one_group(self):
        f = UniformBins(np.ones((2, 3)))
        q = np.full((2, 4), .5)
        y = np.array([2., .5])
        panel = Panel.from_bins(f, q, y, 1.)
        scores, _ = panel.apply(q, y, 1., [1, 1], [1., 2.], 179)
        self.assertFalse(np.asarray(list(scores.values())).any())
