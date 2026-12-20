import itertools
import unittest

import numpy as np

from experiments.adaptive_audit import continuum,replay
from experiments.adaptive_menu import GRID,Learner,repair,gradient,interpolate
from experiments.price_core import build


class Dynamic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_both_price_limits_and_ties(self):
        raw = np.array(list(itertools.product((-2.,0.,.5,1.5),repeat=4)),float)
        g = np.array([0.,.3,.8,1.])
        for importance in (np.ones(4),np.array([.4,2.,.05,5.])):
            z = repair(raw,0.,g,importance)
            self.assertTrue(np.all(np.diff(z,axis=1)>=0.))
            for target in (-2.,-.5,0.,.5,1.,2.):
                y = np.full(len(raw),target)
                coeff = 1.+(1. if target>=0 else -1.)*g
                d = np.sign(z-y[:,None])
                if target==0.:
                    d[z==target] = -1.
                actual = abs(z-target)-abs(raw-target)
                support = d*(z-raw)
                self.assertTrue(np.all(actual<=support+1.e-12))
                self.assertLessEqual(np.max(np.sum(support*(coeff*importance),axis=1)),1.e-11)
                for j in range(raw.shape[1]):
                    o = gradient(raw,z,y,0.,g)[j,j]
                    self.assertAlmostEqual(o,float(support[:,j].sum()*coeff[j]),places=10)

    def test_every_mixture(self):
        rng = np.random.default_rng(1994)
        p = rng.random(7)
        weights = rng.dirichlet(np.ones(7),143)
        law = Learner(1.,p)
        cumulative = np.zeros((len(GRID),len(weights)))
        vals = []
        for n in (1,20,15,112,13,40,50,8)*10:
            x = rng.standard_normal((n,len(p)))*np.exp(rng.uniform(-3.,4.))
            labels = rng.choice([1.,0.,-2.,4.,10.],size=n)
            view = law.publish(x)
            mix = np.sum(x[:,None,:]*weights[None,:,:],axis=2)
            coeff = 1.+np.where((labels>=1.)[:,None],GRID,-GRID)
            dose = (abs(view.ordered-labels[:,None])*coeff).sum(0)
            cumulative += dose[:,None]-np.sum(coeff[:,:,None]*abs(mix-labels[:,None])[:,None,:],axis=0)
            law.update(x,view,labels)
            vals.append(law.scale)
            for upper in (law.total,law.bound()):
                alt = np.sum(upper[:,None,:]*weights[None,:,:],axis=2)
                self.assertTrue(np.all(cumulative<=alt+1.e-8))
            with self.assertRaises(ValueError):
                law.update(x,view,labels)
        self.assertGreater(len(set(vals)),2)
        self.assertLessEqual(law.capital.sum(),1.+1.e-10)

    def test_interpolation_is_sharp(self):
        grid = np.array([0.,1.])
        q = np.linspace(0.,1.,1001)
        for truth in (-4.,8.):
            z = np.array([[-2.,4.]])
            price = 1.+np.sign(truth)*q
            exact = price*abs(interpolate(grid,z,q)[0]-truth)
            bound = ((1.-q)*abs(truth+2.)+q*abs(truth-4.)*(1.+np.sign(truth))
                     +q*(1.-q)*6.)
            np.testing.assert_allclose(exact,bound)
        self.assertEqual(continuum(np.zeros((2,1)),np.array([6.]),grid),1.5)
        self.assertEqual(continuum(np.array([[3.],[2.]]),np.array([0.]),grid),3.)

    def test_separate_days(self):
        rng = np.random.default_rng(3434)
        x = np.round(rng.normal(size=(300,4)),2)
        y = np.round(rng.normal(size=300),2)
        prior = np.ones(4)
        days = rng.integers(0,30,len(y))
        before = days<=15
        first,rec = replay(x,y,0.,days,"P31",prior)
        second,_ = replay(x,y+10.*(days>=15),0.,days,"P31",prior)
        for k,v in first.items():
            np.testing.assert_array_equal(v[before],second[k][before])
        self.assertTrue(np.any(first["P31"]!=second["P31"]))
        self.assertEqual(rec[0]["cross"],0)
        view = Learner(0.,prior)
        view.update(x,view.publish(x),y)
        whole = view.publish(x).ordered
        separate = np.vstack([view.publish(row[None]).ordered for row in x])
        np.testing.assert_allclose(whole,separate,atol=1.e-14,rtol=1.e-14)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Learner(4.,[.25,0.,.75])
        with self.assertRaises(ValueError):
            Learner(4.,[.25,.75],grid=[0.,1.,1.])
        with self.assertRaises(ValueError):
            Learner(4.,[.25,.75],rates=[.55])
        with self.assertRaises(ValueError):
            Learner(4.,[.25,.75]).publish(np.ones((1,3)))
        with self.assertRaises(ValueError):
            interpolate(GRID,np.ones((1,len(GRID))),[1.2])
