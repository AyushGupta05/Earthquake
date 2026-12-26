import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.online import parameters,priority,Stream,cost
from experiments.online_scan import scan,LIBRARY,build,SOURCE


def solve(objective,rows,right,bounds):
    out=linprog(objective,A_ub=rows,b_ub=right,bounds=bounds,method="highs")
    if not out.success:
        raise AssertionError(out.message)
    return out.fun


def offline(prices,history,j):
    # Evaluate each priority directly as a separate LP in each arrival's
    # individual price pieces, with one cumulative budget per arrival.
    q,b,d=zip(*history)
    values=np.repeat((np.array(q)<=j).astype(float),len(prices))
    budget=np.kron(np.tri(len(history)),prices)
    return -solve(-values,budget,np.cumsum(b),[(0,v) for v in np.ravel(d)])


def extensible(prices,history,s):
    # Endpoints of the current action permitting a full continuation against
    # a joint saturating sequence. No use of the analytic reserve or oracle.
    prefix=history[:-1]
    arrivals=[history[-1]]
    mass=sum(v[1] for v in history)
    for j in reversed(range(s.m)):
        for l in reversed(range(len(prices))):
            d=np.zeros_like(prices)
            d[l]=mass/prices[l]
            arrivals.append((j,0.,d))
    n=len(arrivals)
    k=len(prices)
    bounds=[(0,v) for _,_,d in arrivals for v in d]
    rows=[np.tile(prices,n)]
    rhs=[s.cash+history[-1][1]]
    now=np.zeros(k*n)
    now[:k]=1.
    for h in range(n):
        for j in range(s.m):
            if h and arrivals[h][0]>j:
                continue
            marker=np.zeros((n,k))
            marker[:h+1]=(np.array([v[0] for v in arrivals[:h+1]])<=j)[:,None]
            rows.append(-marker.ravel())
            rhs.append(s.gain[j]-s.beta*offline(prices,prefix+arrivals[:h+1],j))
    return solve(now,rows,rhs,bounds),-solve(-now,rows,rhs,bounds)


class ViabilityTests(unittest.TestCase):
    def test_breaks_and_invalid(self):
        np.testing.assert_equal(priority([0.,1.e-5,.01,.2,.23,1.]),[6,5,2,0,0,0])
        for c in ([],[0.],[1.,.8],[.1,.1],[.5,np.nan]):
            with self.assertRaises(ValueError):
                Stream(c)
        with self.assertRaises(ValueError):
            Stream([1.],gamma=1.001)
        with self.assertRaises(ValueError):
            Stream([1.]).step(7,0.,[1.],0.)
        with self.assertRaises(ValueError):
            scan([1.],[1],[0],[2.],[[1.,.2]],[0.])

    def test_offline_and_exact_viability_interval(self):
        rng=np.random.default_rng(37846)
        for h in range(18):
            m=1+h%3
            c=np.sort(rng.uniform(.08,1.,2+h%2))
            s=Stream(c,m,[.2,1.,1.,.7][h%4])
            history=[]
            for _ in range(4):
                row=(rng.integers(m),rng.exponential(.14)*rng.integers(2),
                     rng.random(len(c))*rng.integers(2,size=len(c)))
                history.append(row)
                bounds=extensible(c,history,s)
                result=s.step(*row,rng.random())
                np.testing.assert_allclose([result.lower,result.upper],bounds,atol=2.e-8,rtol=0.)
                np.testing.assert_allclose(s.opt,[offline(c,history,j) for j in range(m)],
                                           atol=1.e-9,rtol=0.)

    def test_sharp_universal_factor(self):
        for k,m in [(1,1),(1,5),(4,1),(5,3),(24,7)]:
            c=np.arange(1,k+1,dtype=float)**2/k**2
            s=Stream(c,m)
            mass=1.5
            s.step(0,mass,np.zeros(k),0.)
            self.assertAlmostEqual(s.reserve,mass)
            for j in reversed(range(m)):
                for i in reversed(range(k)):
                    d=np.zeros(k)
                    d[i]=mass/c[i]
                    t=s.step(j,0.,d,d.sum())
                    self.assertAlmostEqual(s.gain[j],mass*s.beta/c[i],places=8)
                    self.assertAlmostEqual(t.lower,t.upper,places=8)
            self.assertAlmostEqual(s.cash,0.,places=8)

    def test_truncation_causality_and_batch_start(self):
        if not LIBRARY.exists() or LIBRARY.stat().st_mtime<SOURCE.stat().st_mtime:
            build()
        rng=np.random.default_rng(2173)
        n=116
        for m,k,gamma in ((1,2,1.),(5,4,0.),(7,24,1.),(3,11,.5)):
            c=np.arange(1,k+1,dtype=float)**2/k**2
            start=rng.random(n)<.04
            start[0]=True
            q=rng.integers(m,size=n)
            credit=rng.exponential(.07,size=n)*(rng.random(n)<.4)
            d=rng.exponential(.34,size=(n,k))*(rng.random((n,k))<.25)
            target=rng.exponential(.5,size=n)*rng.integers(2,size=n)
            output=scan(c,start,q,credit,d,target,m,gamma)
            np.testing.assert_array_equal(output[:37],
                scan(c,start[:37],q[:37],credit[:37],d[:37],target[:37],m,gamma))
            for i in range(n):
                if start[i]:
                    s=Stream(c,m,gamma)
                t=s.step(q[i],credit[i],d[i],target[i])
                np.testing.assert_allclose(output[i,[0,1,2,3,4,6,7]],
                    [t.movement,t.paid,t.cash,t.reserve,t.required,s.opt[-1],s.opt.sum()],
                    atol=1.e-8,rtol=0.)
            alt=scan(c,start,q,credit,d,target,m,gamma,True)
            beta=parameters(c,m,gamma)[-1]
            self.assertGreaterEqual(alt[:,5].min()+1.e-7,beta)
            self.assertTrue(np.all(alt[:,2]+1.e-9>=alt[:,3]))
            for i in range(n):
                self.assertAlmostEqual(cost(c,d[i],alt[i,0]),alt[i,1])
                if start[i]:
                    account=0.
                account+=credit[i]-alt[i,1]
                self.assertAlmostEqual(account,alt[i,2])

    def test_zero_and_extreme_targets(self):
        s=Stream([.1,.5],2,0.)
        t=s.step(0,.1,[.5,1.],2.)
        self.assertAlmostEqual(t.movement,.6)
        t=s.step(0,.5,[.8,.3],.125)
        self.assertAlmostEqual(t.movement,.125)
        self.assertEqual(t.reserve,0.)
        t=s.step(1,0.,[0.,0.],1.)
        self.assertEqual(t.upper,0.)


if __name__=="__main__":
    unittest.main()
