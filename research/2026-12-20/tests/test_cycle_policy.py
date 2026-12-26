import unittest
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from experiments import exchange_policy as old
from experiments import yardstick
from experiments.predictable_policy import fit as previous
from experiments.cycle_policy import (METHODS, DIRECT, PRIMARY, SHARED, DENSE, JOINT, SOURCES, PREVIOUS,
                                       learn, gain_audit, fit, CONFIGS)
from experiments.cycle_audit import forecast, predict
from experiments.cycle_checks import example
from experiments.midpoint import Law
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
            self.assertEqual(set(new.rule.scores), {*SOURCES, JOINT})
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
                self.assertGreaterEqual(row["lower"]+1.e-10, row["original"])
                self.assertGreaterEqual(row["upper"], row["lower"])
            for row in gain_audit(new, q, y[::-1]):
                k = row["method"]
                if k != DENSE:
                    self.assertGreaterEqual(row["actual_point"]+1.e-11, row["oracle_lower"])
                    self.assertGreaterEqual(row["actual_point_high"]+1.e-11, row["oracle_high"])
            for row in gain_audit(new, q, y*0.):
                self.assertEqual(row["actual_point_high"], 0.)
            for k in z:
                np.testing.assert_array_equal(z[k], new.rule.issue(q)[k])

    def test_direct(self):
        q, y, weights = example()
        f = UniformBins(np.ones((len(y), 8)), lower=-1., width=.75)
        law = Law(f, q, y, 2., weights[0], np.ones((len(q), 2)))
        tabs = law.tables()
        old = {k:np.diagonal(tabs[k], axis1=1, axis2=2) for k in SOURCES}
        rule = learn(law, old)
        out = rule.issue(q)
        np.testing.assert_allclose(out[PRIMARY], y, atol=1.e-12)
        np.testing.assert_allclose(out[SHARED], q[:, 0])
        np.testing.assert_allclose(out[DENSE], y, atol=1.e-9)
        with self.assertRaises(ValueError):
            rule.issue(q[:, :-1])
        no_tail = Law(f, q, y, 7., weights[0], np.ones((len(q), 2)))
        tabs = no_tail.tables()
        rule = learn(no_tail, {k:np.diagonal(tabs[k], axis1=1, axis2=2) for k in SOURCES})
        self.assertEqual(rule.searches[DENSE].status, "zero mass")
        np.testing.assert_array_equal(rule.issue(q)[PRIMARY], rule.issue(q)[PREVIOUS])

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
