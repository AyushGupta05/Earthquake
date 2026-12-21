import unittest

import numpy as np

from experiments.assignment_checks import energy, exact, insertion, matchings, polynomial, signed


class ExactTests(unittest.TestCase):
    def test_matches(self):
        self.assertEqual([len(matchings(n)) for n in range(2,7)],[1,3,3,15,15])
        with self.assertRaises(ValueError):
            matchings(7)

    def test_spectrum(self):
        pattern = np.array([[1.,-1.],[-1.,1.]])
        for d in (0.,.2,.9):
            f = 1.+d*pattern
            p = f*.25
            eig = np.linalg.eigvalsh(energy(p,f))
            np.testing.assert_allclose(eig,[0.,0.,0.,(1.-d*d)/(2.*(1.+d*d))],atol=1.e-14)
            for n in (3,4):
                rows = list(exact(n,p,f,"check",16))
                v = signed(n,d,d,16)
                self.assertAlmostEqual(rows[-1]["exact"],n*v["mse"]/(1.-d*d))
                self.assertGreaterEqual(v["reduction"],-1.e-12)

    def test_independence(self):
        f = np.ones((2,2))
        for n in (2,3,4,5):
            for row in exact(n,f/4.,f,"null",18):
                r = 1.-(n//2)/(n-1)
                expected = 1./n+(1.-1./n)*polynomial(row["length"],r)
                self.assertAlmostEqual(row["exact"],expected)
                self.assertAlmostEqual(row["conditional"],1./n)

    def test_bad_model(self):
        z = signed(4,.8,0.,256)
        self.assertGreater(z["dispersion"],0.)
        self.assertLess(z["reduction"],0.)
        self.assertAlmostEqual(z["mean"],.2,delta=.005)

    def test_repeated_tokens(self):
        f = np.array([[1.,2.,4.],[.8,1.,.2],[.4,.2,.1]])
        a,b = insertion(f,[2,2,0],2,np.eye(3))
        self.assertTrue((a>0.).all())
        np.testing.assert_allclose(a,b)
        a,b = insertion(np.ones_like(f),[1,0,0],2,np.eye(3))
        np.testing.assert_allclose(a,np.ones(3)/3.)
