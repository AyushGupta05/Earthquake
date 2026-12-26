import unittest

import numpy as np

from experiments.projection import UniformBins
from experiments.station_trees import Forest
from experiments.survival_tree import upper,encode,boundary,average,switches,COL,EPS


def tree():
    # Repeated tests of the same quantity within one path and across two trees.
    q = EPS
    return Forest(dict(base=.2,features=10,root=[0,7],nodes=[
        [COL,q,1,4],[COL,0.,2,3],[-1,-1.,0,0],[-1,1.,0,0],
        [COL,1.125*q,5,6],[-1,-.5,0,0],[-1,.5,0,0],
        [1,.4,8,9],[-1,.75,0,0],[COL,q,10,11],[-1,.2,0,0],[-1,.3,0,0]]))


class Tests(unittest.TestCase):
    def test_survival(self):
        f = UniformBins([[1.,1.,1.],[0.,1.,0.],[1.,0.,1.e-30]],lower=-1.,width=.5)
        self.assertEqual(upper(f,0.)[2],1.e-30)
        self.assertEqual((1.-f.prob(0.))[2],0.)
        np.testing.assert_allclose(upper(f,-.25),[.5,.5,1.e-30])
        np.testing.assert_allclose(upper(f,-9.),1.)
        np.testing.assert_allclose(upper(f,9.),0.)
        with self.assertRaises(ValueError):
            upper(f,np.nan)

    def test_integral(self):
        op = tree()
        grid = np.linspace(0.,4*EPS,129)
        x = np.zeros((len(grid),10))
        x[::2,1] = .5
        expected = []
        # Independent integration by the midpoint rule on the known dyadic cells.
        # The integration grid includes every transition as a boundary.
        for row,v in zip(x,grid):
            design = np.tile(row,(256,1))
            design[:,COL] = encode(v+EPS*((np.arange(256)+.5)/256.-.5),"resolved")
            expected.append(op.predict(design).mean())
        actual = average(op,x,grid,boundary(op))
        np.testing.assert_allclose(actual,expected,atol=1.e-12,rtol=0.)
        a,b = x[0].copy(),x[0].copy()
        a[COL],b[COL] = 0.,2*EPS
        self.assertEqual(switches(op,a,b),(2,2))
        self.assertEqual(switches(op,a,a),(0,0))

    def test_invariant_band(self):
        op = tree()
        s = np.linspace(0.,.5*EPS,25)
        x = np.zeros((len(s),10))
        a = average(op,x,s,boundary(op))
        np.testing.assert_allclose(a,a[0])
        np.testing.assert_array_equal(encode(s,"resolved"),0.)
        with self.assertRaises(ValueError):
            average(op,x,s,np.zeros(1))

    def test_unrelated_splits(self):
        op = Forest(dict(base=1.,features=10,root=[0],nodes=[
                [1,.5,1,2],[-1,.1,0,0],[-1,.2,0,0]]))
        x = np.random.default_rng(3).random((17,10))
        s = x[:,COL].copy()
        np.testing.assert_allclose(average(op,x,s,boundary(op)),op.predict(x))
        np.testing.assert_array_equal(average(None,x,s,[]),0.)
