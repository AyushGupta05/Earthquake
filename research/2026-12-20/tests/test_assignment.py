import unittest

import numpy as np

from experiments.assignment import path, schedule, lookup, energy


class Trial(unittest.TestCase):
    def test_path(self):
        # Literal label updates using independent Python arithmetic.
        for n in (1,2,3,10,51):
            rng = np.random.default_rng(170+n)
            vals = rng.integers(0,6,n)/3.
            pos = np.floor(vals*2.).astype(int)
            q = rng.uniform(-1.,3.,(n,6))
            f = rng.uniform(.1,1.,(n,4))
            w = rng.uniform(.5,1.,n)
            w /= w.mean()
            t = 1.
            order,u = schedule(n,500,32)
            actual,info = path(vals,pos,w,q,f,t,2,order,u)
            labels = list(range(n))
            errors = np.abs(q-t)
            for j,record in enumerate(actual):
                changed = calls = moves = 0
                if j:
                    for k in range(n//2):
                        a,b = order[j-1,k*2:k*2+2]
                        x,z = pos[labels[a]],pos[labels[b]]
                        odds = f[a,z]*f[b,x]/(f[a,x]*f[b,z])
                        if u[j-1,k] < odds/(1.+odds):
                            ya,yb = vals[labels[a]],vals[labels[b]]
                            changed += ya!=yb
                            calls += (ya>=t)!=(yb>=t)
                            labels[a],labels[b] = labels[b],labels[a]
                            moves += 1
                y = vals[labels]
                loss = np.abs(q-y[:,None])
                g = loss[:,[0]]-loss
                v = np.array([(f[i,2]/f[i,c])/sum(f[:,2]/f[:,c])
                              for i,c in enumerate(pos[labels])])
                e = (errors[:,[0]]-errors)*v[:,None]
                expected = np.average([g,g*(y>=t)[:,None],e],axis=1,weights=w)
                np.testing.assert_allclose(expected,record,atol=2.e-14)
                np.testing.assert_allclose(info[j],[moves,changed,calls,np.mean(w*v),
                                                    sum(y>=t),np.mean(w*(y>=t))])
            scaled = f*rng.uniform(.1,3.,n)[:,None]*np.arange(1.,5.)
            out,log = path(vals,pos,w,q,scaled,t,2,order,u)
            np.testing.assert_allclose(out,actual,atol=2.e-14)
            np.testing.assert_allclose(log,info,atol=2.e-14)

    def test_schedule_and_grid(self):
        order,r = schedule(3,[31,41],3)
        rng = np.random.default_rng([31,41])
        for i in range(2):
            np.testing.assert_equal(order[i],rng.permutation(3))
            self.assertEqual(r[i,0],rng.random())
        y = np.array([-8.,-.5,.49,.5,1.5,900.])
        np.testing.assert_array_equal(lookup(y,-.5,1.,3),[0,0,0,1,2,2])
        self.assertEqual(lookup(.49,-.5,1.,3).item(),0)

    def test_dispersion(self):
        arr = np.random.default_rng(34).normal(size=(12,2,4))
        arr -= arr[:,:,[0]]
        er,pair = energy(arr)
        d = arr[:,:,:,None]-arr[:,:,None,:]
        np.testing.assert_allclose(pair,d.var(0).mean((1,2)))
        np.testing.assert_allclose(er,arr[:,:,1:].var(0).mean(1))

    def test_invalid(self):
        args = [[1.,0.],[1,0],[1.,1.],np.eye(2),np.ones((2,2)),1.,1,[[0,1]],[[.01]]]
        out,_ = path(*args)
        np.testing.assert_allclose(out[0,0],[0.,-1.])
        np.testing.assert_allclose(out[1,0],[0.,1.])
        for k,bad in ((1,[2,0]),(1,[1.,1.]),(2,[1.,2.]),(3,np.eye(3)),(4,np.eye(2)),
                      (4,np.full((2,2),np.inf)),(5,np.nan),(6,2),(7,[[1,1]]),
                      (7,[[1,-1]]),(8,[[1.]]),(8,[])):
            tmp = args.copy()
            tmp[k]=bad
            with self.assertRaises(ValueError):
                path(*tmp)
