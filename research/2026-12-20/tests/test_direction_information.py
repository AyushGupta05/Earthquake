import math
import unittest
import warnings

import numpy as np
from scipy.optimize import minimize

from experiments.direction_information import KL_REQUIRED, bound, centered_log, reverse_kl, checked_sum, excess, grouped, exact_total


class BlockInformation(unittest.TestCase):

    def test_two_point_asymmetric_and_rescaling(self):
        for factor in (1.,1.e-60,1.e65):
            d,v,_,_ = reverse_kl(np.array([-4.,1.])*factor)
            self.assertAlmostEqual(d,.5*math.log(.5/.2)+.5*math.log(.5/.8))
            np.testing.assert_allclose(v,[.4,1.6],rtol=1.e-12)
        r=bound([-4.,1.],True)
        self.assertEqual(r["ratio"],4.)
        self.assertAlmostEqual(r["draws"]*d,KL_REQUIRED)

    def test_signs_boundaries_and_invalid(self):
        self.assertEqual(bound([0.,0.],False)["status"],"one_sided")
        self.assertEqual(bound([-2.,0.],True)["status"],"one_sided")
        self.assertEqual(bound([-1.,1.],False)["status"],"weak_boundary")
        self.assertEqual(bound([-1.,1.],True)["status"],"failed")
        self.assertEqual(bound([2.,-1.],False)["status"],"failed")
        for v in ([],[np.nan],[1.,-1.],[0.,-1.],[1.,2.],[[1.],[-2.]]):
            with self.assertRaises(ValueError):
                reverse_kl(v)

    def test_exact_and_ambiguous_ties(self):
        b=np.full(5,3.)
        y=np.arange(5.)
        np.testing.assert_array_equal(excess(y,b,b,b,20),np.zeros(5))
        self.assertEqual(checked_sum(np.zeros(5)),0.)
        self.assertEqual(checked_sum(np.array([1.,-1.])),0.)
        self.assertGreater(checked_sum(np.array([1.,-1.+1.e-15])),0.)
        a=b+np.spacing(3.)
        np.testing.assert_array_equal(excess(y,b,a,b,20),
                                      np.array([1.,1.,1.,1.,-1.])*np.spacing(3.)/20)
        # The sign of the compensated differences survives the big common MAE.
        y=np.array([1.e16,1.e16])
        a=np.array([1.,1.])
        b=np.zeros(2)
        self.assertLess(checked_sum(excess(y,b,a,b,20)),0.)

    def test_cancelling_blocks_and_exact_inputs(self):
        v=np.array([1.,2.**-54,-1.,-2.])
        blocks=grouped(v,np.arange(4),np.array([0,3,4]))
        self.assertEqual(blocks[0],2.**-54)
        self.assertEqual(bound(blocks,True)["status"],"interior")
        b,a=np.zeros(4),v.copy()
        y,high=np.full(4,-5.),np.ones(4,dtype=bool)
        def exact(rows):
            return exact_total(rows,y,b,a,b,high,"step",True)
        d=excess(y,b,a,b,20)
        self.assertEqual(grouped(d,np.arange(4),np.array([0,3,4]),exact)[0],2.**-54/20)
        self.assertEqual(exact_total([0,2],y,b,a,b,high,"slope",True),0)

    def test_rare_mass_and_conditional_equivalence(self):
        sample=np.r_[-100.,np.ones(4)]
        rare=bound(sample,True)
        combined=bound(np.r_[sample,np.zeros(50000)],True)
        self.assertAlmostEqual(rare["draws"],combined["draws"]*5/50005)
        self.assertAlmostEqual(rare["multiple"],combined["multiple"])

    def test_extreme_and_small_signal(self):
        d,v,_,_=reverse_kl([1.e-10,-1.e4,0.,0.])
        self.assertTrue(np.isfinite(d))
        self.assertAlmostEqual(d,.25*math.log((1.+1.e14)**2/(4.e14)),places=11)
        self.assertAlmostEqual(v[0],2.,places=11)
        r=1.e-6
        d,*_=reverse_kl([1-r,-1-r])
        self.assertAlmostEqual(d/(-.5*math.log1p(-r*r)),1.,places=7)
        vals=centered_log(np.array([-1.e-20,1.e-20]))
        np.testing.assert_allclose(vals,[5.e-41,5.e-41],atol=0.,rtol=1.e-12)

    def test_compensated_intercept_and_exact_block_law_sign(self):
        x=[1.,-1.,-1.e-18]
        d,*_=reverse_kl(x)
        self.assertAlmostEqual(d/(1.e-36/12.),1.,places=12)
        a=np.array([1.,2.,-3.])
        b=np.zeros(3)
        y=np.full(3,-5.)
        h=np.ones(3,dtype=bool)
        v=excess(y,b,a,b,20)
        total=checked_sum(v,lambda:exact_total(range(3),y,b,a,b,h,"step",False))
        self.assertEqual(total,0.)
        self.assertEqual(bound(v,False,total=total)["status"],"weak_boundary")
        self.assertEqual(bound(v,True,total=total)["status"],"failed")

    def test_cancellation_against_non_tree_reference(self):
        y,b,a=np.zeros(2),np.ones(2),np.array([3.,9.])
        ref=np.array([1.1001,2.5-1.1001])
        def exact():
            return exact_total(range(2),y,b,a,ref,y>0,"step",False)
        d=excess(y,b,a,ref,20)
        total=checked_sum(d,exact,(a+b+ref).sum())
        self.assertEqual(total,0.)

    def test_independent_simplex_optimization(self):
        # SLSQP can clip intermediate iterates before evaluating this bounded problem.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Values in x were outside bounds during a minimize step",
                                    category=RuntimeWarning, module=r"scipy\.optimize\._slsqp_py")
            self.check_optimizer()

    def check_optimizer(self):
        gen=np.random.default_rng(43)
        for _ in range(16):
            x=gen.uniform(-1.,1.,6)
            x[0],x[-1]=1.,-6.
            p=np.ones(len(x))/len(x)
            result=minimize(lambda q: -np.log(q/p).mean(),p,method="SLSQP",
                            jac=lambda q: -p/q,
                            bounds=[(1.e-10,1.)]*len(x),
                            options={"maxiter":500,"ftol":1.e-13},
                            constraints=[{"type":"eq","fun":lambda q: q.sum()-1.},
                                         {"type":"ineq","fun":lambda q: q@x}])
            self.assertTrue(result.success)
            d,v,_,_=reverse_kl(x)
            self.assertAlmostEqual(result.fun,d,places=10)
            np.testing.assert_allclose(result.x,p*v,atol=1.e-6)
