import itertools
import unittest

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from sklearn.isotonic import IsotonicRegression

from experiments.order_repair import isotonic,Menu


def linear_program(menu,priority):
    """Find the best possible monotone fractional table by a direct sparse LP."""
    k = menu.size
    states = list(itertools.product([0,1],repeat=k))
    rows = []
    n = k*len(states)*menu.levels
    def index(ell,j,i):
        return k*(len(states)*ell+j)+i
    for ell in range(menu.levels):
        for j,b in enumerate(states):
            for sign,side in ((1,menu.over[menu.first<=ell]),(-1,menu.under[menu.last>=ell])):
                for costs in side*priority:
                    terms = {index(ell,j,i):sign*v for i,v in enumerate(costs)}
                    terms[n] = -costs@(np.array(b) if sign==1 else 1-np.array(b))
                    rows.append((terms,0. if sign==1 else -costs.sum()))
            for i in range(k):
                curr = index(ell,j,i)
                if i>0:
                    rows.append(({curr-1:1.,curr:-1.},0.))
                if ell>0:
                    rows.append(({curr:1.,index(ell-1,j,i):-1.},0.))
                for h in range(k):
                    if b[h]==0:
                        next_bit = j+2**(k-1-h)
                        rows.append(({curr:1.,index(ell,next_bit,i):-1.},0.))
    M = csr_matrix(([v for z,_ in rows for v in z.values()],[i for z,_ in rows for i in z],
                    np.cumsum([0]+[len(z) for z,_ in rows])),shape=(len(rows),n+1))
    sol = linprog(np.r_[np.zeros(n),1.],M,[u for _,u in rows],
                  bounds=[(0,1)]*n+[(1,None)],method="highs")
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol.fun


class TestOrderRepair(unittest.TestCase):
    def test_isotonic(self):
        rng = np.random.default_rng(6)
        for n in range(1,61):
            y = rng.normal(size=n)
            w = rng.exponential(size=n)
            q = IsotonicRegression().fit_transform(np.arange(n),y,sample_weight=w)
            np.testing.assert_allclose(isotonic(y,w),q,atol=1.e-12,rtol=0.)

    def test_profiles(self):
        rng = np.random.default_rng(23)
        for n in [1,2,3,4,5,6]:
            for l in range(1,5):
                for kind in ("pinball","absolute","general","ordered"):
                    a = np.exp(rng.normal(size=(l,n)))
                    b = np.exp(rng.normal(size=(l,n)))
                    if kind=="pinball":
                        b = np.tile(np.linspace(.05,.95,n),(l,1))
                        a = 1.-b
                    if kind=="absolute":
                        b = a
                    if kind=="ordered":
                        a = np.exp(np.outer(np.arange(l)/l,np.arange(n)))
                        b = a
                    stamps = np.arange(1,l)
                    menu = Menu.pieces(stamps,a,b)
                    w = rng.uniform(.1,3.,n)
                    rule = menu.compile(w)
                    if kind in ("pinball","ordered"):
                        self.assertAlmostEqual(rule.factor,1.)
                    x = rng.uniform(-1.,l+1.,size=(150,n))
                    x[:50] = np.round(x[:50])
                    q = rule.predict(x)
                    self.assertTrue((np.diff(q,axis=1)>=0.).all())
                    risk = lambda z: (w*(a[index]*np.maximum(z-y,0.)+
                                          b[index]*np.maximum(y-z,0.))).sum(1)
                    for r in np.r_[np.arange(l)*.7,stamps,-2.,l+1.]:
                        y = np.full((150,1),r)
                        index = np.searchsorted(stamps,r,side="right")
                        self.assertTrue((risk(q)<=rule.factor*risk(x)+1.e-10).all())
                    np.testing.assert_array_equal(rule.predict(q),q)
                    if n<=4 and l<=3:
                        self.assertLessEqual(linear_program(menu,w),rule.factor+1.e-8)

    def test_sharp(self):
        for a in np.geomspace(1.,50.,20):
            # Aligned landmark is missing. Positive and negative costs can
            # now correspond to different low/high price schedules.
            cost = np.array([[1.,1.],[1.,a*a]])
            ignorant = Menu([],cost,cost,[0,0],[0,0])
            w = np.array([a,1.])
            t = ignorant.compile(w)
            self.assertAlmostEqual(t.factor,(a+1.)/2)
            self.assertAlmostEqual(linear_program(ignorant,w),t.factor)
            q = t.predict([[3.,2.],[5.,4.]])
            np.testing.assert_allclose(q,[[2.5,2.5],[4.5,4.5]],rtol=0.,atol=1.e-11)
            labeled = Menu.pieces([3.5],cost).compile(w)
            self.assertEqual(labeled.factor,1.)
            # A genuinely adverse ratio even with the correct label landmark.
            adverse = Menu.pieces([3.5],cost[::-1])
            self.assertAlmostEqual(linear_program(adverse,w),t.factor)

    def test_invariants(self):
        with self.assertRaises(ValueError):
            Menu.pieces([3.],[[1.,1.],[0.,3.]])
        with self.assertRaises(ValueError):
            Menu.pieces([2.,1.],np.ones((3,4)))
        with self.assertRaises(ValueError):
            Menu.pieces([],[[1.,1.]]).compile([1.,0.])
        m = Menu.pieces([1.,2.],np.ones((3,4)))
        self.assertEqual(m.compile().predict(np.empty((0,4))).shape,(0,4))
        with self.assertRaises(ValueError):
            m.compile().predict([[1.,2.,3.]])
