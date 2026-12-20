import itertools
import unittest
from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.directional import NAMES
from experiments.one_choice import solve
from experiments.price_core import Market,build
from experiments.projection import UniformBins
from experiments.routing import contributions,train,Program,Gate,WIDTH,single_family,lock_family
from experiments.routing_audit import check_apply
from experiments.screen import HEADS
from experiments.spectral import NAMES as SPEC


def enumerate_all(a):
    g,d,_ = a.shape
    best = 0
    for choice in itertools.product(range(d),repeat=g):
        x,y = -a[np.arange(g),list(choice)].sum(0)
        if min(x,y)>0:
            best = max(best,int(x)*int(y))
    return best


class Routes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_exhaustive(self):
        rng = np.random.default_rng(1980)
        for j in range(100):
            g,d = rng.integers(1,5),rng.integers(2,6)
            a = rng.integers(-10,12,size=(g,d,2))
            if j%2==0:
                a[:,0] = 0
            true = enumerate_all(a)
            r = solve(a,limit=1,tolerance=0.,global_fallback=bool(j%2))
            self.assertGreaterEqual(r.upper,true)
            self.assertLessEqual(r.product,true)
            self.assertGreaterEqual(r.root.quadratic,r.upper-r.product)
            opt = solve(a,limit=5000,tolerance=0.,global_fallback=bool(j%2))
            self.assertEqual(opt.upper,true)
            self.assertEqual(opt.product,true)

    def test_sharp_and_branch(self):
        x = np.array([[[0,0],[-1,-3],[-3,-1]]])
        r = solve(x)
        self.assertEqual(r.root.product,3)
        self.assertEqual(r.root.upper,4)
        self.assertEqual(r.root.rate,Fraction(1,2))
        self.assertEqual(r.root.quadratic,1)
        z = np.array([[[0,0],[-100,-10],[-10,-100],[-54,-54]]])
        r = solve(z,tolerance=0.)
        self.assertEqual(r.root.product,1000)
        self.assertEqual(r.product,54**2)
        self.assertEqual(r.options[0],3)
        with self.assertRaises(ValueError):
            solve(z[:,1:])

    def test_costs(self):
        rng = np.random.default_rng(0)
        n = 110
        p = rng.random((n,101))
        p[:10,45:] = 0.
        f = UniformBins(p)
        y = rng.uniform(1.,8.,n)
        y[:10] = 3.
        w = rng.random(n)
        x = rng.normal(4.,.7,(n,7))
        groups = np.arange(n)//10
        for c in (0.,.5,1.):
            q = Market(f,5.,y,w,c)
            a = q.costs(x)
            a[1] *= q.prior
            predicted = contributions(x,f,5.,y,w,groups,c)
            np.testing.assert_allclose(predicted.sum(0).T,a-a[:,[0]],atol=1.e-10)

    def test_shared_across_deadlines(self):
        programs = []
        winners = []
        for j in range(3):
            t = np.zeros((j+1,len(HEADS)*WIDTH,2))
            t[:,(1+j)*WIDTH+1] = -1./len(t)
            t[:,4*WIDTH+j] = -.6/len(t)
            programs.append(Program(5.,{},{"P30":Gate(None,None)},t))
            winners.append(single_family(t)[0][0]//WIDTH)
        self.assertEqual(winners,[1,2,3])
        for j,rec in enumerate(lock_family(programs)):
            np.testing.assert_array_equal(programs[j].policies["P30_family"].choices,
                                          np.full(j+1,4*WIDTH+j))
            self.assertAlmostEqual(rec["value"],.36)
            self.assertAlmostEqual(rec["fold_high"],.6)

    def test_one_query(self):
        rng = np.random.default_rng(303)
        n = 530
        heads = {name:rng.random((n,101)) for name in HEADS}
        y = rng.uniform(.5,8.,n)
        st = rng.normal(size=(n,4))
        z = rng.normal(size=(n,len(SPEC)))
        u = rng.normal(size=(n,len(NAMES)))
        with threadpool_limits(limits=1):
            model,logs = train(heads,5.,z,st,u,y,np.ones(n),np.arange(n)//6)
            self.assertEqual(set(model.policies),set(row["method"] for row in logs))
            for name,g in model.policies.items():
                selections,_ = g.prequery(z,st,u)
                def access(key,ids):
                    self.assertTrue((selections[ids]==HEADS.index(key)).all())
                    return heads[key][ids]
                pred,count = check_apply(model,name,z,st,u,access)
                self.assertEqual(count.sum(),n)
                self.assertTrue(np.isfinite(pred).all())
