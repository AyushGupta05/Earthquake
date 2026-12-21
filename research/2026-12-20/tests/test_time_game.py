import itertools
import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.stop_policy import build
from experiments.time_game import Game,master,optimize,value


def direct(x,y,w,high,s,units):
    # Enumerate all histories and represent each absolute residual by epigraph variables.
    n,m,d = x.shape
    k = n*m
    rows,z = [],[]
    for sign in (1.,-1.):
        rows.extend(np.column_stack([sign*x.reshape(k,d),-np.eye(k),np.zeros((k,2))]))
        z.extend(sign*np.repeat(y,3))
    a = s[:,0,None]<=s[:,0]
    b = np.all(s[:,None]<=s[None,:],axis=2)
    ref = np.abs(x[:,:,0]-y[:,None])
    for choice in itertools.product(range(3),repeat=n):
        c = np.asarray(choice)
        if (((c[:,None]==0)&a&(c>0)).any() or ((c[:,None]<2)&b&(c==2)).any()):
            continue
        for j,scale in enumerate((w,w*high)):
            f = np.eye(3)[c]*scale[:,None]/(scale.sum()*units[j])
            rows.append(np.r_[np.zeros(d),f.ravel(),np.eye(2)[j]])
            z.append((ref*f).sum())
    # Independent LP oracle approximates the product from above by a dense grid of tangents.
    rows = np.column_stack([rows,np.zeros(len(rows))])
    rates = np.exp(np.linspace(-9.,9.,3001))
    extra = np.zeros((len(rates),rows.shape[1]))
    extra[:,-3] = -2.*rates/3.
    extra[:,-2] = -1./(3.*rates**2)
    extra[:,-1] = 1.
    r = linprog(np.r_[np.zeros(d+k+2),-1.],A_ub=np.vstack([rows,extra]),
          b_ub=np.r_[z,np.zeros(len(rates))],A_eq=np.r_[np.ones(d),np.zeros(k+3)][None,:],b_eq=[1.])
    if not r.success:
        raise ArithmeticError(r.message)
    return value(*r.x[-3:-1]),-r.fun


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_full_oracle(self):
        rng = np.random.default_rng(66)
        for _ in range(6):
            x = rng.normal(size=(4,3,5))
            x[:,:,0] += .9
            x[:,:,3] += 1.7
            y = rng.uniform(-.45,.45,4)
            w = rng.uniform(.2,2.,4)
            high = np.arange(4)>=2
            s = rng.integers(0,2,(4,2))
            game = Game(x,y,w,high,dict(x=s))
            result = optimize(game,limit=130,abs_tol=1.e-7,rel_tol=1.e-5)
            lo,hi = direct(x,y,w,high,s,game.units)
            self.assertLessEqual(lo,result.upper+1.e-7)
            self.assertLessEqual(result.lower,hi+1.e-7)
            self.assertLess(hi-result.lower,2.e-4)
            self.assertEqual(result.upper,result.dual.verify(result.planes))

    def test_certificate_at_early_exit(self):
        rng = np.random.default_rng(1231)
        x = rng.normal(size=(35,3,4))
        y = rng.uniform(size=35)
        x[:,:,0] += 1.45
        for mode in ("fixed","average","adaptive","prophet","linear"):
            g = Game(x,y,np.ones(35),y>.5,dict(a=x[:,:2,0],b=x[:,:2,2]),mode)
            early = optimize(g,limit=3)
            lo = 0.
            trial = rng.dirichlet([1.]*4,100)
            for u in trial:
                saving,plane = g.separate(u)
                lo = max(lo,value(*saving))
                test = rng.dirichlet([1.]*4)
                self.assertTrue((np.einsum("ij,j->i",np.array(plane),test)+1.e-7>=g.separate(test)[0]).all())
            self.assertLessEqual(lo,early.upper+1.e-8)
            end = optimize(g)
            self.assertLessEqual(early.lower,end.lower+1.e-9)
            self.assertLessEqual(end.upper,early.upper+1.e-9)
            self.assertTrue(np.allclose(g.separate(end.weights)[0],end.gains))

    def test_deadline_relation(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(80,3,3))
        x[:,:,0] += 2.
        y = rng.normal(size=80)
        seq = {}
        u = np.array([.3,.4,.3])
        for mode in ("fixed","average","adaptive","prophet","linear"):
            g = Game(x,y,np.ones(len(y)),y>0.,dict(x=x[:,:2,0]),mode)
            seq[mode] = g.separate(u)[0]
        for a,b in (("linear","adaptive"),("prophet","adaptive"),("adaptive","fixed"),
                     ("fixed","average")):
            self.assertTrue((seq[a]<=seq[b]+1.e-12).all())

    def test_empty_and_trivial(self):
        for a in (True,False):
            g = Game(np.ones((5,3,3)),np.zeros(5),np.ones(5),np.full(5,a),{},mode="average")
            answer = optimize(g)
            self.assertEqual(answer.lower,0.)
            self.assertEqual(answer.supported,a)
            self.assertEqual(answer.weights.tolist(),[1.,0.,0.])
            if a:
                self.assertEqual(answer.upper,0.)
            else:
                self.assertTrue(np.isnan(answer.upper))

    def test_conflicting_endpoints(self):
        # Any change with positive high savings incurs a mean loss.
        dual = master(([[0.,-1.,.1]],[[0.,9.,-1.]]),[1.])
        self.assertAlmostEqual(dual.upper,0.)
        self.assertEqual(len(dual.prices),1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Game(np.ones((4,3,2)),np.zeros(3),np.ones(4),np.ones(4,bool),{})
        with self.assertRaises(ValueError):
            master(([[1.]],[[2.]]),[-1.])
