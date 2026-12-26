import itertools
import unittest
from dataclasses import replace

import numpy as np
from scipy.optimize import linprog

from experiments.stop_policy import Family,build


def vertices(score):
    return np.stack([score,np.column_stack([score[:,0],np.full(len(score),-np.inf)])],1).reshape(-1,2)


def closure(score,d):
    v = vertices(score)
    # U(larger) >= U(smaller), with U in [0,1]. Equal scores constrain both directions.
    i,j = np.nonzero(np.all(v[:,None,:]<=v[None,:,:],axis=2))
    a = np.eye(len(v))[i]-np.eye(len(v))[j]
    w = np.stack([d[:,1]-d[:,2],d[:,0]-d[:,1]],1).ravel()
    res = linprog(-w,A_ub=a,b_ub=np.zeros(len(a)),bounds=(0,1))
    if not res.success:
        raise AssertionError(res.message)
    return d[:,2].sum()-res.fun


def brute(score,d):
    # Direct enumeration of stop/continue decisions, independent of the lifting.
    n = len(d)
    one = score[:,0,None]<=score[:,0]
    three = np.all(score[:,None,:]<=score[None,:,:],axis=2)
    answer = -np.inf
    for options in itertools.product(range(3),repeat=n):
        k = np.asarray(options)
        if ((k[:,None]==0)&one&(k>0)).any() or ((k[:,None]<=1)&three&(k==2)).any():
            continue
        answer = max(answer,d[np.arange(n),k].sum())
    return answer


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_brute_tied(self):
        rng = np.random.default_rng(70)
        for n in range(1,7):
            for _ in range(16):
                s = rng.integers(0,3,size=(n,2))
                cost = rng.integers(-9,10,size=(n,3))
                q = Family(s)
                report = q.solve(cost,True)
                q.confirm(report,cost)
                self.assertEqual(report.regret,brute(s,cost))

    def test_ties_and_zero(self):
        d = np.array([[0.,5.,0.],[0.,-8.,0.]])
        for cost in (d,d[::-1],np.zeros_like(d)):
            q = Family(np.zeros((2,2)))
            report = q.solve(cost,True)
            q.confirm(report,cost)
            self.assertEqual(report.steps[0],report.steps[1])
            self.assertEqual(report.regret,0.)
        s = np.array([[3.,9.],[3.,7.],[4.,0.]])
        cost = np.array([[0.,8.,0.],[5.,1.,9.],[7.,-4.,-1.]])
        self.assertEqual(Family(s).solve(cost).steps.tolist(),[1,2,0])

    def test_linear_program(self):
        rng = np.random.default_rng(7)
        for n in (1,6,20):
            for _ in range(6):
                s = rng.integers(0,n,size=(n,2))
                q = Family(s)
                for i in range(2):
                    d = rng.normal(size=(n,3))
                    r = q.solve(d,True)
                    q.confirm(r,d)
                    self.assertAlmostEqual(r.regret,closure(s,d))
                    self.assertLess(r.paths,2*n)
                    self.assertEqual(q.solve(d).regret,r.regret)

    def test_damage(self):
        f = Family(np.array([[4.,5.],[5.,6.]]))
        cost = np.array([[3.,2.,1.],[0.,5.,9.]])
        r = f.solve(cost,True)
        self.assertGreater(r.paths,0)
        for wrong in (replace(r,flow=2.*r.flow),replace(r,arcs=r.arcs[:,::-1]),
                      replace(r,regret=99.),replace(r,steps=3-r.steps)):
            with self.assertRaises(ValueError):
                f.confirm(wrong,cost)

    def test_invalid(self):
        for s in ([],np.zeros((0,2)),np.zeros((1,3)),[[1.,np.nan]]):
            with self.assertRaises(ValueError):
                Family(s)
        q = Family([[2.,-1.]])
        for cost in ([[1.,2.,np.inf]],np.zeros((2,3))):
            with self.assertRaises(ValueError):
                q.solve(cost)
