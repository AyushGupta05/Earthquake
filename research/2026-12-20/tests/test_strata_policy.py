import unittest
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from experiments import exchange_policy as old
from experiments import yardstick
from experiments.predictable_policy import fit as previous
from experiments.strata_policy import (METHODS, DIRECT, PRIMARY, SOURCES, PREVIOUS,
                                       learn, gain_audit, fit, CONFIGS)
from experiments.strata_audit import forecast, predict
from experiments.strata_checks import example, gains
from experiments.projection import UniformBins
from experiments.spectral import NAMES as SPEC


def inputs(n=192):
    rng = np.random.default_rng(19400)
    station,spec = rng.normal(size=(n,4)),rng.normal(size=(n,len(SPEC)))
    h = rng.random((n,101))
    p = UniformBins(h).quantile(.5)
    r = p+rng.normal(size=n)
    b = yardstick.block(h,r,p,p-.2,5.,station,spec,rng.normal(size=(n,7)))
    return b,old.view(b,5.,station,spec),p+.6*rng.normal(size=n),rng.uniform(.4,2.,n),np.arange(n)//6


class Policies(unittest.TestCase):
    def test_frozen(self):
        b, x, y, w, g = inputs()
        with threadpool_limits(1):
            prior, _, _ = previous(b, x, y, w, g, 5.)
            new, rows, checks = fit(b, x, y, w, g, 5.)
            self.assertEqual(set(new.rule.scores), set(SOURCES))
            self.assertEqual({row["method"] for row in rows}, set(CONFIGS))
            self.assertEqual(len(checks), 6)
            q0, ref = prior.predict(b, x)
            q, z = new.predict(b, x)
            np.testing.assert_array_equal(q, q0)
            for name in SOURCES:
                np.testing.assert_array_equal(new.rule.scores[name], prior.gains[name])
                np.testing.assert_array_equal(z[name], ref[name])
            self.assertEqual(set(z), {*METHODS, DIRECT})
            one = new.predict(b.part([1]), {k:v[[1]] for k, v in x.items()})[1]
            for key in z:
                self.assertAlmostEqual(z[key][1], one[key][0])
            for row in rows:
                self.assertGreaterEqual(row["lower"]+1.e-10, row["old_utility"])
                self.assertGreaterEqual(row["upper"], row["lower"])
            for row in gain_audit(new, q, y[::-1]):
                k = row["method"]
                if k in CONFIGS or k in SOURCES:
                    self.assertGreaterEqual(row["actual_point"]+1.e-11, row["oracle_lower"])
                    self.assertGreaterEqual(row["actual_point_high"]+1.e-11, row["oracle_high"])
            for row in gain_audit(new, q, y*0.):
                self.assertEqual(row["actual_point_high"], 0.)
            for k in z:
                np.testing.assert_array_equal(z[k], new.rule.issue(q)[k])

    def test_direct(self):
        q, t, y, w = example()
        g = gains(q, t, y, w)
        op = learn(q, t, w, {PREVIOUS:g}, primary_only=True)
        vals = op.issue(q)
        np.testing.assert_allclose(vals[PRIMARY], y)
        self.assertEqual(set(op.searches), {PRIMARY})
        with self.assertRaises(KeyError):
            learn(q, t, w, {PREVIOUS:g})
        g[1] = 0.
        other = learn(q, t, w, {k:g for k in SOURCES})
        common = other.issue(q)
        for val in common.values():
            np.testing.assert_array_equal(val, q[:, 1])

    def test_roles(self):
        role = SimpleNamespace(panel=np.array([0,1]),test=np.array([1,2]),testfold=0)
        with self.assertRaises(ValueError):
            predict("stead",role,None,None,None,[2,4],[0,1],0,{},np.arange(2))
        role.test = np.array([2,3])
        refs = {"mix":np.zeros((2,3))}
        with self.assertRaises(ValueError):
            forecast("stead","archive",refs,np.zeros(4),np.array([2,1,2,3]),None,
                     [(role,np.arange(2),None,None)],{})
        with self.assertRaises(ArithmeticError):
            forecast("stead","archive",refs,np.zeros(4),np.arange(4),None,[],{})
