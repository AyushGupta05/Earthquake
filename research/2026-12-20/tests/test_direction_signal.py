import unittest
import numpy as np

from experiments.direction_floor import Market
from experiments.direction_signal import Law, check_group, common, adversary
from experiments.direction_signal_prices import optimum, affine_threshold, supporting_plane


class SignalTests(unittest.TestCase):
    def test_added_mean_at_identity_and_dual_sign(self):
        m=Market([0.,1.],[.9,.1])
        law=Law(m,.1,.05,.9)
        for form in ("shrink","affine","free"):
            val,gap=check_group([law],form)
            self.assertLess(max(gap.values()),1.e-8)
            self.assertAlmostEqual(val,optimum(law,form).value)
        self.assertAlmostEqual(optimum(law).value,.9+.1/17.)
        no=Law(m,.1,-.01,1.)
        self.assertAlmostEqual(common([no],False)[0],0.)
        self.assertAlmostEqual(common([no],True)[0],0.)
        high=Law(Market([1.],[1.]),1.,0.,1.,1.)
        self.assertAlmostEqual(adversary(high,np.array([0.,1.]),np.zeros(2))[0],0.)
        self.assertAlmostEqual(common([high],True)[0],1.)

    def test_infeasible_cap_and_eligible_constant(self):
        m=Market([0.,1.],[.9,.1])
        self.assertIsNone(optimum(Law(m,.1,.02,1.,.021)))
        m=Market([.6,1.],[.9,.1])
        self.assertIsNone(optimum(Law(m,.1,-.3,0.,.4),"shrink"))
        self.assertIsNotNone(optimum(Law(m,.1,-.3,0.,.4),"affine"))

    def test_no_false_value_when_saving_is_slightly_negative(self):
        m=Market([0.,1.],[.9,.1])
        for s in (-1.5e-9,-1.e-18):
            d=Law(m,.1,s,1.)
            for method in ("free","shrink","affine"):
                self.assertEqual(optimum(d,method).value,0.)

    def test_strict_budget_shrinkage_repair(self):
        m=Market([0.,.125,1.],[.125,.5625,.3125])
        d=Law(m,.3125,-.5,1.,.03125)
        self.assertAlmostEqual(optimum(d,"shrink").value,7./24.)
        self.assertAlmostEqual(check_group([d],"shrink")[0],7./24.)
        self.assertIsNone(optimum(Law(m,.3125,-.5,1.,.05),"shrink"))

    def test_non_affine_strict_example(self):
        for m,p,s,expected,aff in (
            (Market([0.,.1,.9,1.],[.55,.25,.15,.05]),.05,.1,.16729,.15254),
            (Market([0.,.1,1.],[.55,.4,.05]),.001,.081,.12766,.08990)):
            self.assertGreater(s,affine_threshold(m))
            d=Law(m,p,s,0.)
            self.assertAlmostEqual(check_group([d])[0],expected,places=5)
            self.assertAlmostEqual(check_group([d],"affine")[0],aff,places=5)
            self.assertAlmostEqual(optimum(d).value,expected,places=5)

    def test_ordinary_planes_against_direct_expectation(self):
        rng=np.random.default_rng(30)
        m=Market(np.r_[0.,rng.random(200),1.],np.r_[150.,rng.random(200),30.])
        d=Law(m,.04,.03,.4)
        for _ in range(80):
            l=rng.random()
            c=rng.random()*l
            k=rng.random()*(1.-l)
            a=k+rng.random()*(l-c)
            params=np.array([k,l,a,c])
            plane,b=supporting_plane(d,params)
            cost=np.maximum(np.maximum(-k,k-2*(1.-l)*m.x),a+(c+l-2)*m.x)
            self.assertAlmostEqual(plane@params+b,m.mass@cost-l*d.s,places=11)
            params=np.array([a,c,c*rng.random()])
            h=params[2]
            plane,b=supporting_plane(d,params)
            cost=np.maximum(-a,a+c-h-2*(1.-h)*m.x)
            self.assertAlmostEqual(plane@params+b,m.mass@cost-h*d.s-d.p*(c-h)*d.r,places=11)

    def test_strict_and_weak_numerical_boundaries(self):
        from experiments.direction_signal_prices import status
        self.assertEqual(status(None,.1,True),"infeasible")
        self.assertEqual(status(0.,0.,True),"tie_strict_fail")
        self.assertEqual(status(.1,.1,False),"boundary_equal")
        self.assertEqual(status(.1+1.e-8,.1,False),"boundary_near")
        self.assertEqual(status(.2,.1,False),"pass")
        self.assertEqual(status(.05,.1,True),"miss")

    def test_two_environment_controls_and_invalid_bounds(self):
        a=Law(Market([0.,.32,1.],[.5,.4,.1]),.1,.04,.5)
        b=Law(Market([0.,.8,1.],[.6,.2,.2]),.1,.02,.3)
        val,gaps=check_group([a,b])
        self.assertLess(max(gaps.values()),1.e-8)
        self.assertLessEqual(val,min(optimum(a).value,optimum(b).value)+1.e-8)
        with self.assertRaises(ValueError):
            Law(a.m,.01,.03,1.01)
        with self.assertRaises(ValueError):
            common([],False)
