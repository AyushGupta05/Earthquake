import unittest

import numpy as np

from experiments.assignment_transport import balance,integrate


class TransportTests(unittest.TestCase):
    def test_dense(self):
        for n in (1,3,7,20,37):
            rng = np.random.default_rng(77+n)
            f = np.exp(rng.normal(size=(n,6)))
            y = rng.integers(-10,16,n)/3.
            cells = np.floor(y+2.).clip(0,5).astype(int)
            plan = balance(f,cells)
            prob = (plan.prob/plan.counts)[:,plan.inverse]
            np.testing.assert_allclose(prob.sum(0),1.,atol=3.e-10)
            np.testing.assert_allclose(prob.sum(1),1.,atol=1.e-13)
            a = f[:,cells]
            for _ in range(200):
                a /= a.sum(1,keepdims=True)
                a /= a.sum(0)
            np.testing.assert_allclose(prob,a,atol=3.e-10)
            q = rng.uniform(-10.,10.,(n,15))
            q[:,0] = 2.5
            q[:,1] = y
            w = rng.uniform(.1,10.,n)
            loss = abs(q[:,:,None]-y[None,None,:])
            for t in (-11.,-2.,0.,1.,2.5,y[0],10.):
                answer = integrate(plan,y,w,q,t)
                for j,mask in enumerate([np.ones(n),y>=t]):
                    truth = np.einsum("ijk,ik,k,i->j",loss[:,:1]-loss,prob,mask,w/w.sum())
                    np.testing.assert_allclose(answer[j],truth,atol=1.e-12)
                    if not mask.any():
                        np.testing.assert_array_equal(answer[j],0.)

    def test_invalid(self):
        for f,c in ((np.ones((2,3)),[-1,0]),(np.zeros((2,3)),[1,1]),
                    (np.eye(3),[1,2]),(np.ones((2,2)),[1,2])):
            with self.assertRaises(ValueError):
                balance(f,c)
        f = np.array([[.1,.9],[.2,.8]])
        with self.assertRaises(ArithmeticError):
            balance(f,[0,1],max_iter=1)
        plan = balance(f,[1,0])
        with self.assertRaises(ValueError):
            integrate(plan,[0.,1.],[1.,1.],np.eye(2),.5)
