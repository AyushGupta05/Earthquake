import unittest

import numpy as np

from experiments.enrichment import decisions,probability,rate,fractions,NAMES


class TestEnrichment(unittest.TestCase):
    def test_optimum(self):
        q = np.array([0.,.01,.25,.75,1.])
        p = np.full_like(q,.06)
        g = fractions(q,p)
        grid = np.linspace(0.,1.,1501)
        for k,c in (("P47",1.),("P47_half",.5),("P47_twice",2.),("P47_four",4.)):
            def value(w):
                return (w-.5*w*w)*q-c*p*w
            self.assertTrue((value(g[k])+1.e-12>=value(grid[:,None])).all())
        for v in fractions(q,np.zeros_like(q)).values():
            self.assertFalse(v.any())
        with self.assertRaises(ValueError):
            fractions(q,p-.1)

    def test_prior_does_not_use_test_label(self):
        fold = np.array([0,0,1,1,1,2])
        high = np.array([False,True,True,False,False,False])
        z = rate(fold,high)
        np.testing.assert_allclose(z,[.25,.25,1./3,1./3,1./3,.4])
        high[:2] = ~high[:2][::-1]
        high[0] = True
        np.testing.assert_array_equal(z[:2],rate(fold,high)[:2])

    def test_intervene(self):
        q = probability(np.eye(101)[[50,55,60]],5.)
        np.testing.assert_allclose(q,[0.,.5,1.])
        anchor = np.array([1.,2.,3.])
        v = np.array([0.,1.,5.])
        out = decisions(np.full(3,.25),q,anchor,v,anchor,v,v,anchor)
        self.assertEqual(tuple(out),NAMES)
        np.testing.assert_allclose(out["P47"],[1.,1.5,4.5])
        np.testing.assert_allclose(out["P47_up"],[1.,2.,4.5])
        np.testing.assert_allclose(out["P47_fixed50"],(anchor+v)*.5)
