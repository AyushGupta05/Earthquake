import itertools
import unittest
from fractions import Fraction
import numpy as np

from experiments.direction_closure import close_interval, close_unstructured, fill_interval
from experiments.direction_simulation import (LEVEL, BETS, GRID, WORLDS, Environment,
                                              lower_limit, sequence, tally, cap)


def brute(matrix, alpha, structured):
    m=matrix.shape[1]
    good=np.ones(m,dtype=bool)
    if structured:
        for p in range(m+1):
            for q in range(p,m+1):
                for left,right in itertools.product(range(len(matrix)),repeat=2):
                    total=sum(matrix[left,:p])+sum(matrix[right,q:])
                    if alpha*total < p+m-q:
                        good[:p] = False
                        good[q:] = False
    else:
        for i in range(1,2**m):
            bad=np.array([bool(i&(1<<j)) for j in range(m)])
            if alpha*matrix.min(axis=0)[bad].sum() < sum(bad):
                good[bad]=False
    return good


class ClosureTests(unittest.TestCase):

    def test_literal_enumeration_and_inclusions(self):
        rng=np.random.default_rng(777)
        for m in [1,2,3,4,7]:
            for k in [1,2,5]:
                e=rng.lognormal(mean=3.8,sigma=2.,size=(16,k,m))
                interval=close_interval(e)
                plain=close_unstructured(e)
                for pos,x in enumerate(e):
                    np.testing.assert_array_equal(interval[pos],brute(x,LEVEL,True))
                    np.testing.assert_array_equal(plain[pos],brute(x,LEVEL,False))
                weak=close_interval(e.min(axis=1,keepdims=True))
                self.assertFalse((plain&~weak).any())
                self.assertFalse((weak&~interval).any())
                np.testing.assert_array_equal(fill_interval(interval),interval)

    def test_zero_all_ties_and_one_sided(self):
        e=np.full((2,2,9),1./LEVEL)
        self.assertTrue(close_interval(e).all())
        self.assertTrue(close_unstructured(e).all())
        self.assertFalse(close_interval(np.nextafter(e,0.)).any())
        self.assertFalse(close_unstructured(np.nextafter(e,0.)).any())
        self.assertTrue(close_interval(e+1.).all())
        e*=0.
        e[0,:,0]=1.e20
        e[1,:,-1]=1.e20
        v=close_interval(e)
        self.assertTrue(v[0,0] and v[1,-1])
        self.assertEqual(v.sum(),2)
        for bad in (-e,np.array([[[np.nan]]]),np.zeros((3,4)),np.zeros((0,2,3))):
            with self.assertRaises(ValueError):
                close_interval(bad)

    def test_separate_witnesses(self):
        # Every location has at least one small e-value, yet each row
        # contradicts an entire side of any proposed null configuration.
        e=np.array([[[200.,0.,0.,0.,200.],[0.,200.,0.,200.,0.]]])
        self.assertTrue(close_interval(e)[0,2])
        self.assertFalse(close_interval(e.min(axis=1,keepdims=True)).any())

    def test_truth_with_decimal_rational_arithmetic(self):
        def f(x):
            return Fraction(str(x))
        for worlds in WORLDS.values():
            for env in worlds:
                p=f(env.prevalence)
                u,l=f(env.upper),f(env.lower)
                c=f(env.middle) if env.middle is not None else None
                def risk(t):
                    a=Fraction(16,100) if c is not None else 1-p
                    return a*t+(1-p-a)*abs(t-(c or 0))+p*(1-t)
                expected=np.array([[risk(f(s))<risk(u),f(s)>l] for s in GRID])
                np.testing.assert_array_equal(env.truth,expected.T)
                np.testing.assert_array_equal(env.truth,fill_interval(env.truth))

    def test_pointwise_e_validity_and_caps(self):
        for worlds in WORLDS.values():
            for env in worlds:
                p=env.atoms[2]
                factors=np.exp(env.coefficients.reshape(len(p),2,len(GRID),len(BETS)))
                mean=np.einsum("i,ijkl->jkl",p,factors)
                self.assertLessEqual(mean[~env.truth].max(),1.+1.e-12)
                all3=np.array(list(itertools.product(range(len(p)),repeat=3)))
                counts=np.array([np.bincount(v,minlength=len(p)) for v in all3])
                ew=p[all3].prod(axis=1)
                log_e=env.log_e(counts)
                actual=np.einsum("i,ijk->jk",ew,np.exp(log_e))
                np.testing.assert_allclose(actual,(mean**3).mean(axis=-1),atol=2.e-11)
                self.assertLessEqual(cap(log_e).max(),(len(GRID)+3)/LEVEL)

    def test_order_lower_bound_and_scoring(self):
        decisions=sequence(np.array([[True,False,True,True]]),np.array([2,0,1,3]))
        np.testing.assert_array_equal(decisions,[[True,False,True,False]])
        out=tally({"one":decisions},np.array([True,False,False,True]))["one"]
        self.assertEqual((out["hit_count"],out["false_count"],out["safe_hit_count"]),(1,1,0))
        self.assertEqual(out["recovered_sq"],1)
        v=lower_limit(np.array([0,0,1,5]),np.array([0,10,1,5]),.025)
        np.testing.assert_allclose(v,[0.,0.,.025,.025**.2])
        with self.assertRaises(ValueError):
            _=Environment(1.1,.4,.2).atoms
