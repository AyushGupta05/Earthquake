import unittest

import numpy as np

from experiments.useful_vote import decide,learn,movement,NAMES,share


class TestVote(unittest.TestCase):
    def test_exact_lengths(self):
        y = np.array([0.,6.,6.,6.,7.])
        p = np.array([[0.,0.],[4.,9.],[9.,4.],[4.,9.],[7.,7.]])
        e = np.array([[2.,2.],[7.,7.],[5.,5.],[2.,11.],[8.,4.]])
        w = np.array([10.,1.,2.,1.,1.])
        a,b = movement(y,w,p,e,5.)
        np.testing.assert_allclose(a,[8.,4.])
        np.testing.assert_allclose(b,[14.,9.])
        rev,len2 = movement(y,w,e,p,5.)
        np.testing.assert_allclose(rev,a*-1+b)
        np.testing.assert_allclose(len2,b)
        expected = 12.**2/(12.**2+2.*11.**2)
        self.assertAlmostEqual(learn(y,w,w,p,e,5.)["common"],expected)

    def test_agreement(self):
        for h in np.linspace(0.,1.,21):
            for votes in (1,2):
                for c in (1.,2.,3.):
                    g = share(h,1.,votes,c)
                    def energy(x):
                        return h**votes*(x-1.)**2+c*(1.-h)**votes*x**2
                    self.assertLessEqual(energy(g),energy(np.linspace(0.,1.,1001)).min()+1.e-10)
        self.assertEqual(share(0.,0.),0.)
        with self.assertRaises(ValueError):
            share(.4,.3)

    def test_policies(self):
        x = np.linspace(1.,5.,11)
        row = dict(common=.5,single=0.,equal=.4,cost3=.3,separate=.2,reverse=.5,event=.6)
        out = decide(row,x,x+1,x-1,x+2,x,x+.25,x+1,x-2,x+.5)
        self.assertEqual(tuple(out),NAMES)
        np.testing.assert_allclose(out["P49"],x+.5)
        np.testing.assert_allclose(out["P49_keep"],x+.5-.625)
        np.testing.assert_allclose(out["P49_add"],x)
        np.testing.assert_allclose(out["P49_single"],x-1)
