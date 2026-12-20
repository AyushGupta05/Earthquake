import itertools
import unittest

import numpy as np

from experiments.profile_audit import (Audit,DESIGNS,STEPS,design,leverage,minimum_log,
                                        sharp_bound,sharp_masses)


def extremes(count):
    a=[[1.,i/j] for i,j in zip(count[:-1],count[1:])]
    return np.array([np.cumprod([1.,*p]) for p in itertools.product(*a)])


class ProfileAuditTest(unittest.TestCase):
    def test_envelope(self):
        rng=np.random.default_rng(704)
        for i in range(60):
            n=np.cumsum(rng.integers(1,21,size=1+i%9))
            m=rng.uniform(.01,1.,size=len(n))
            prob=extremes(n)*m
            prob/=prob.sum(1)[:,None]
            peak=leverage(n,m)
            np.testing.assert_allclose(prob.max(axis=0),peak,rtol=1.e-13)
            self.assertLessEqual(peak.sum(),sharp_bound(n)+1.e-13)
            self.assertLessEqual(sharp_bound(n),1.+.25*np.log(n[-1]/n[0])+1.e-13)
            optimal=sharp_masses(n)
            self.assertTrue((optimal>0.).all())
            self.assertAlmostEqual(sharp_bound(n),leverage(n,optimal).sum(),places=12)
            for mode in DESIGNS[:-1]:
                q,w=design(n,m,mode)
                self.assertAlmostEqual(w,(prob/q).max(),places=12)
                self.assertLessEqual(peak.sum(),w+1.e-13)
            b=rng.normal(size=(10,len(n)))
            low=minimum_log(n,b,m,"all")
            exact=np.min(np.einsum("ij,kj->ik",b/m,prob),axis=1)
            self.assertTrue((low<=exact+1.e-12).all())
            np.testing.assert_allclose(low,exact,rtol=2.e-9,atol=2.e-9)

    def test_log_wealth_never_exceeds_fixed_profile(self):
        rng=np.random.default_rng(831)
        c=np.array([1,1,2,2,4,5,6,9,11])
        m=rng.uniform(.1,1.,len(c))
        z=np.sort(rng.uniform(-1.,1.,size=(len(c),len(STEPS))),axis=1)
        for name in DESIGNS:
            a=Audit(c,m,name)
            p=extremes(a.size)
            if name=="row_only":
                p=p[:1]
            pi=p[:,a.index]*a.mass
            pi/=pi.sum(1)[:,None]
            log=np.zeros((len(p),len(STEPS),len(a.stakes)))
            best=np.zeros(len(STEPS))
            best.fill(-np.inf)
            for draws in [2,4,8,16]:
                ids=a.draw(draws,rng)
                if not len(ids):
                    break
                _,n,q,k=a.pending
                known=pi[:,a.known]
                for profile in range(len(pi)):
                    for i,rc,den in zip(ids,n,q):
                        # Ordinary unbiased factor before applying Jensen's inequality.
                        val=(np.sum(known[profile,:,None]*z[a.known],0)+pi[profile,i]/den*z[i])/k
                        log[profile]+=rc*np.log1p(-val[:,None]*a.stakes)
                best=np.maximum(best,np.log(np.exp(log).mean(axis=-1)).min(axis=0))
                a.reveal(ids,z[ids],np.zeros(len(ids),bool))
                self.assertTrue((a.evidence<=best+1.e-11).all())
                self.assertTrue((np.diff(a.evidence)<=1.e-9).all())
                self.assertEqual(a.select(.05),0.)  # no witnessed high label

    def test_one_step_validity(self):
        # Exhaust the next sampled event at a fixed history with a true null.
        count=np.array([1,2,5,5])
        move=np.array([.3,.4,.1,.2])
        score=np.array([1.,-.8,1.,1.])
        for mode in DESIGNS[:-1]:
            a=Audit(count,move,mode)
            a.known[1]=True
            ix,remaining=a.remaining()
            q,k=design(a.size,remaining,mode)
            p=q[a.index[ix]]*a.mass[ix]/remaining[a.index[ix]]
            for w in extremes(a.size):
                weights=a.mass*w[a.index]
                weights/=weights.sum()
                if np.sum(weights*score)<0.:
                    continue
                log=np.log1p(-.8*score)
                lhs=np.exp((weights[1]*log[1]+weights[ix]*log[ix]/p)/k)
                self.assertLessEqual(float(np.sum(p*lhs)),1.+1.e-12)

    def test_disclosure_and_census(self):
        a=Audit(np.array([1,2]),np.array([2.,1.]))
        rng=np.random.default_rng(436)
        ids=a.draw(1,rng)
        with self.assertRaises(ValueError):
            a.draw(1,rng)
        with self.assertRaises(ValueError):
            a.reveal(1-ids,-np.ones((1,5)),[True])
        a.reveal(ids,-np.ones((1,5)),[True])
        ids=a.draw(1,rng)
        a.reveal(ids,-np.ones((1,5)),[True])
        self.assertEqual(a.select(.001),1.)
        self.assertEqual(a.draw(1,rng).size,0)


if __name__=="__main__":
    unittest.main()
