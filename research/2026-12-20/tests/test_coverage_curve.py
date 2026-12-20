import itertools
import unittest

import numpy as np

from experiments.coverage_curve import Leaf, build, LIBRARY, SOURCE
from experiments.exposure_policy import support
from experiments.coverage_forest import fit, movement, partition, pairs
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.spectral import NAMES


def all_weights(n):
    levels, j = np.unique(n, return_inverse=True)
    for bits in itertools.product([0,1], repeat=len(levels)-1):
        w = np.r_[1., np.cumprod(np.where(bits, levels[:-1]/levels[1:], 1.))]
        yield w[j]


def independent_root(b, margin):
    count, j = np.unique(b.n, return_inverse=True)
    lo, hi = 0., 1.
    for _ in range(55):
        mid = (hi+lo)/2
        z = np.bincount(j, weights=b.mass*(2*np.minimum(mid,b.u)-(1+margin)*mid))
        worst = -support(count,-z)[0]
        if worst >= 0:
            lo = mid
        else:
            hi = mid
    return lo


class CoverageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not LIBRARY.exists() or LIBRARY.stat().st_mtime < SOURCE.stat().st_mtime:
            build()

    def test_explicit_profiles_everywhere(self):
        rng = np.random.default_rng(9137)
        for _ in range(160):
            k = int(rng.integers(1, 65))
            u = np.clip(rng.normal(.4, .52, k), 0., 1.)
            size = rng.choice([1,2,4,5,8,100,202], k)
            leaf = Leaf(u, rng.exponential(size=k), size)
            w = np.array(list(all_weights(leaf.n)))
            for margin in (0., .06, .4):
                ans = leaf.envelope(margin)
                self.assertLessEqual(len(ans.knots), np.sum((u>0)&(u<1))+len(np.unique(size))-1)
                self.assertTrue(np.all(np.diff(ans.knots)>=0.))
                self.assertTrue((ans.jumps>0.).all())
                x = np.unique(np.r_[np.linspace(0.,1.,101), u, ans.knots, ans.limit, ans.peak])
                g = leaf.mass*(2*np.minimum(x[:,None], leaf.u)-(1+margin)*x[:,None])
                v = np.einsum("cn,sn->cs", w, g)
                expected = v.min(0)
                np.testing.assert_allclose(ans.value(x), expected, rtol=0., atol=3.e-13)
                self.assertAlmostEqual(ans.value(ans.peak), max(expected), places=11)
                self.assertGreaterEqual(ans.value(ans.limit), -1.e-12)
                if ans.limit < 1.:
                    self.assertAlmostEqual(ans.value(ans.limit), 0., places=11)
                self.assertAlmostEqual(ans.limit, independent_root(leaf,margin), places=10)
                for key, weights in (("rows", np.ones(k)),("events",leaf.n.min()/leaf.n)):
                    np.testing.assert_allclose(leaf.envelope(margin,key).value(x),
                                               np.einsum("sn,n->s",g,weights), atol=1.e-12)
            steps = leaf.steps()
            self.assertTrue(np.all((steps>=0.) & (steps<=1.)))

    def test_ties_slope_zero_and_unsorted_sizes(self):
        a = Leaf([0,1],[1,1],[1,1])
        self.assertEqual(a.envelope().limit, 0.)
        self.assertEqual(a.envelope(0.).limit, 1.)
        self.assertEqual(a.envelope(0.).peak, 0.)
        b = Leaf([0, .25], [1,1], [1,1])
        self.assertEqual(b.envelope(0.).limit, .25)
        self.assertAlmostEqual(Leaf([1],[1],[5]).envelope().limit, 1.)
        x = Leaf([.25,.25,.25], [1,2,3], [5,3,4])
        self.assertAlmostEqual(x.envelope().limit, .5/1.06)
        self.assertAlmostEqual(x.envelope().peak, .25)
        with self.assertRaises(ValueError):
            Leaf([1],[0],[1])
        with self.assertRaises(ValueError):
            Leaf([1],[1],[1.5])
        with self.assertRaises(ValueError):
            x.envelope(kind="unknown")

    def test_long_path(self):
        rng = np.random.default_rng(54)
        n = 4000
        b = Leaf(rng.uniform(size=n), rng.uniform(size=n), np.arange(1,n+1))
        a = b.envelope()
        self.assertLessEqual(len(a.knots),2*n-1)
        self.assertGreater(a.limit,0.)
        self.assertAlmostEqual(a.value(a.limit),0.,places=10)

    def test_honest_leaves_and_issue(self):
        rng = np.random.default_rng(700)
        seq = np.repeat(np.arange(51), 31)
        n = len(seq)
        p = UniformBins(rng.exponential(size=(n,101)))
        r = p.quantile(.45)
        t = 7.
        spec = rng.normal(size=(n,len(NAMES)))
        station = rng.normal(size=(n,3))
        size = rng.choice([1,4,10,14],n)
        y = r+rng.normal(.8,1.,n)
        w = rng.uniform(.4,3.,n)
        model = fit(p,r,t,spec,station,y,w,size,seq,repeats=2)
        result = model.issue(p,r,spec,station)
        d = movement(p,r,t,model.prevalence)
        self.assertTrue(np.all(result["P17"]<=result["P17_endpoints"]+1.e-8))
        self.assertGreater(np.sum(result["P17"]-r),0.)
        for x in result.values():
            self.assertTrue(np.all((x>=r)&(x<=ceiling(r,t)+1.e-12)))
            self.assertFalse((abs(y-x)[y>=t]>abs(y-r)[y>=t]+1.e-12).any())
        u = np.clip((y-r)/np.maximum(d,1.e-9),0.,1.)
        # Verify every estimating example in a tree, including all coverage extremes.
        for train,seed in pairs(seq,2):
            self.assertFalse(np.intersect1d(seq[train],seq[~train]).size)
            a = partition(spec,u,w*d,size,train,seed,True)
            z = ~train
            issued = d[z]*a.predict(spec[z])[:,0]
            gain = w[z]*(abs(y[z]-r[z])-abs(y[z]-r[z]-issued)-.06*issued)
            for profile in all_weights(size[z]):
                self.assertGreaterEqual(np.sum(profile*gain), -1.e-10)
