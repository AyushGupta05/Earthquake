import unittest
import numpy as np

from experiments.direction_floor import Market, Converter, loss
from experiments.direction_floor_validation import discrepancy
from experiments.direction_floor_prices import prices, summaries


class FloorTests(unittest.TestCase):
    def test_law_with_no_credit_and_unusable_side(self):
        m=Market([0.,1.],[.8,.2])
        self.assertEqual(m.base,0.)
        self.assertAlmostEqual(m.floor(0.),0.)
        self.assertAlmostEqual(m.floor(.2),.25)
        self.assertIsNone(m.floor(.1,.12))
        self.assertIsNone(m.needed(.3))
        self.assertFalse(prices(m,0.,1.05,100.)["possible"])
        # At .25 all information is required in this two-point example.
        self.assertAlmostEqual(m.needed(.25),.2)
        self.assertAlmostEqual(m.needed(.25,best=True),.2)
        np.testing.assert_allclose(m.converter(.2,-.05).apply([.1,.9]),[.2,.2])

    def test_exact_split_weight_ties_and_near_ties(self):
        m=Market([0,.4,.5,.6,.7,.8,.9,1],[7,1,1,1,1,1,1,1])
        self.assertEqual(m.floor(0.),.4)
        self.assertEqual(m.needed(.4),0.)
        u=Market([0,1],[.500000000001,.499999999999])
        self.assertEqual(u.floor(0.),0.)
        self.assertGreater(u.needed(.9),0.)
        self.assertFalse(prices(u,0.,.9,100.)["no_credit_needed"])
        self.assertIsNone(u.needed(1.))
        self.assertIsNone(u.floor(0.,1.e-14))

    def test_inverse_at_attainable_endpoint_and_tiny_signal(self):
        m=Market([0.,1.],[2.,1.])
        for best in (True,False):
            self.assertEqual(m.floor(m.mean,best=best),.5)
            self.assertEqual(m.needed(.5,best=best),m.mean)
            self.assertIsNone(m.needed(np.nextafter(.5,1.),best=best))
            u=Market([0.,1.],[1.,1.])
            self.assertEqual(u.floor(1.e-18,best=best),1.)

    def test_conservative_roundtrip_and_almost_flat_cost(self):
        m=Market([0.,1.],[5.,1.])
        t=m.floor(m.mean)
        self.assertLess(t,.2)
        self.assertIsNotNone(m.needed(t))
        self.assertIsNone(m.needed(.2))
        u=Market([0.,1.],[1.,np.nextafter(1.,2.)])
        self.assertLess(u.base,1.5e-16)
        self.assertIsNotNone(u.floor(1.5e-16,1.4e-16))
        self.assertGreater(u.converter(.05,1.5e-16).weight,0.)

    def test_large_near_tie(self):
        atoms=np.r_[0.,.25,1.,np.linspace(.751,.999,126)]
        for epsilon in [0.,2.**-130]:
            weights=np.r_[1.-2.**-53,2.**-52,1.-2.**-53,np.full(126,epsilon)]
            m=Market(atoms,weights)
            self.assertAlmostEqual(m.floor(0.),.5,places=11)
            self.assertGreater(m.needed(.6),m.base)

    def test_flat_medians_and_oracle(self):
        m=Market([0.,1.],[1.,1.])
        self.assertEqual(m.base,0.)
        self.assertEqual(m.floor(0.),1.)
        self.assertEqual(m.needed(.9),0.)
        m=Market([.4],[1.])
        self.assertAlmostEqual(m.base,.4)
        self.assertAlmostEqual(m.floor(0.),.8)
        self.assertAlmostEqual(m.floor(0.,.4),.4)
        self.assertIsNone(m.needed(.9))
        self.assertEqual(Market([1.],[1.]).floor(0.),1.)
        self.assertEqual(Market([0.],[1.]).floor(0.),0.)

    def test_pointwise_inequality_and_residual_translation(self):
        random=np.random.default_rng(972)
        z,v,a,c,l= random.uniform(size=(5,3000))
        a,c = np.minimum(a,c),np.maximum(a,c)
        t=l*a+(1.-l)*c
        k=(1.-l)*c
        q=np.maximum(t,l*v+k)
        rhs=l*loss(v,z)+np.maximum.reduce([-k,k-2*(1.-l)*z,t-(2.-l)*z])
        self.assertTrue((loss(q,z)<=rhs+1.e-14).all())
        y=random.uniform(-2.,4.,size=len(v))
        b=random.uniform(-1.,1.,size=len(v))
        d=np.maximum(.6-b,0.)
        use=d>0
        zn=np.clip((y[use]-b[use])/d[use],0.,1.)
        diff=np.abs(y-b-d*q)-np.abs(y-b)
        np.testing.assert_allclose(diff[use],d[use]*loss(q[use],zn),atol=1.e-14)
        self.assertTrue((diff[y>=.6]<=-d[y>=.6]*t[y>=.6]+1.e-14).all())

    def test_large_support_inversion_against_free_profile_lp(self):
        from experiments.direction_floor_validation import floors_lp
        weights=np.ones(157)
        weights[0]=200.
        m=Market(np.linspace(0.,1.,157),weights)
        for index,best in enumerate((False,True)):
            for gap in (0.,.025):
                for saving in (.04,.13,.2):
                    t=m.floor(saving,gap,best)
                    self.assertAlmostEqual(floors_lp(m,t,saving)[index],-gap,places=8)
                for t in (.1,.25,.49):
                    s=m.needed(t,gap,best)
                    if s is None:
                        self.assertGreater(floors_lp(m,t,m.mean)[index],-gap)
                    else:
                        self.assertAlmostEqual(floors_lp(m,t,s)[index],-gap,places=8)

    def test_exact_plateau_and_narrow_endpoint_slope(self):
        from fractions import Fraction
        m=Market([0.,.5,1.],[5.,2.**-50,5.-2.**-50])
        self.assertEqual(m.floor(m.base),.5)
        a,b=1.+1.e-10,1.-1.e-10
        u=Market([0.,1.],[a,b])
        t=1.-1.e-9
        p=Fraction(b)/(Fraction(a)+Fraction(b))
        s=(1-2*p)*Fraction(t)/(1-Fraction(t))
        self.assertAlmostEqual(u.needed(t),float(s),places=15)

    def test_roundoff_on_two_equal_opposite_gains(self):
        b=np.array([1.-2.**-52,1.])
        y=np.array([-3.,2.])
        d=2.-b
        a=b+2.**-52
        m=Market([0.,1.],d)
        row=summaries(m,b,y,d,y>=2.,d>0.,a,d.sum(),100.,1.,"tree",0.)
        self.assertEqual(row["achieved_pct"],0.)
        self.assertEqual(row["floor"],0.)

    def test_exact_attainability_and_tiny_reference_saving(self):
        from experiments.direction_floor_prices import cell, PROPOSALS, TREE
        for extra in (False,True):
            b=np.array([0.,1.,3.]) if extra else np.array([0.,1.])
            y=np.array([0.,11.,3.+2.**-51]) if extra else np.array([0.,11.])
            aux=b.copy()
            aux[1]=2.
            ref=b.copy()
            if extra:
                ref[2]=y[2]
            points={key:aux for key in PROPOSALS}
            points.update({TREE:b,"mix":ref,"pool":ref})
            costs,rows=cell("audit","small",3,y,2.,points)
            if extra:
                self.assertGreater(costs[1]["ordinary_gap_pct"],0.)
                self.assertIsNone(costs[1]["constant_ceiling"])
            else:
                self.assertTrue(rows[0]["enough"])
                self.assertEqual(rows[0]["floor"],.5)

    def test_equal_credit_and_reference_ratio_at_two_fifths(self):
        from experiments.direction_floor_prices import cell, PROPOSALS, TREE
        b,y=np.array([-2.,1.]),np.array([-1.,2.])
        points={key:y for key in PROPOSALS}
        points[TREE]=b
        costs,rows=cell("audit","small",3,y,2.,points)
        self.assertEqual(costs[1]["perfect_ceiling"],.25)
        self.assertFalse(costs[1]["possible"])  # Exact reference high error is zero.
        self.assertTrue(rows[0]["enough"])

    def test_oracle_reference_with_nondyadic_atom(self):
        from experiments.direction_floor_prices import cell, PROPOSALS, TREE
        b,y=np.zeros(2),np.array([1.,6.])
        points={key:np.array([1.,3.]) for key in PROPOSALS}
        points[TREE]=b
        costs,_=cell("audit","small",3,y,3.,points)
        self.assertEqual(costs[1]["perfect_ceiling"],1./3.)
        points["mix"][1]=np.nextafter(3.,4.)
        costs,_=cell("audit","small",3,y,3.,points)
        self.assertIsNone(costs[1]["perfect_ceiling"])

    def test_target_fraction_matches_exact_residual_knot(self):
        from experiments.direction_floor_prices import cell, PROPOSALS, TREE
        b,y=np.array([0.,0.,4.]),np.array([1.,20.,0.])
        points={key:np.array([1.,3.,4.]) for key in PROPOSALS}
        points.update({TREE:b,"mix":np.zeros(3),"pool":b})
        costs,rows=cell("audit","small",3,y,3.,points)
        self.assertTrue(costs[1]["possible"])
        self.assertTrue(rows[len(PROPOSALS)]["enough"])

    def test_reference_is_an_interior_projection(self):
        from experiments.direction_floor_prices import cell, PROPOSALS, TREE
        b,y=np.array([-1.,-2.]),np.array([2.,-2.])
        points={key:np.array([.2,-1.]) for key in PROPOSALS}
        points[TREE]=b
        _,rows=cell("audit","small",3,y,2.,points)
        self.assertEqual(rows[len(PROPOSALS)]["floor"],0.)

    def test_exact_constant_credit_against_reference(self):
        from experiments.direction_floor_prices import cell, PROPOSALS, TREE, exact_sum
        from fractions import Fraction
        b,y=np.zeros(3),np.array([.1,.1,1.])
        points={key:np.full(3,.1) for key in PROPOSALS}
        points[TREE]=b
        costs,_=cell("audit","small",3,y,1.,points)
        self.assertEqual(costs[1]["constant_ceiling"],.1)
        x=[2.**-1074,-1.,3.4,1.01e12,1.e-13,-1.e12]
        self.assertEqual(exact_sum(x).exact,sum(map(Fraction,x)))

    def test_original_endpoint_equal_to_exact_five_percent(self):
        from experiments.direction_floor_prices import cell, PROPOSALS, TREE
        b,y=np.array([.3]),np.array([10.5])
        points={key:np.array([1.]) for key in PROPOSALS}
        points.update({TREE:b,"mix":np.array([.5]),"pool":np.array([.5])})
        costs,rows=cell("audit","small",3,y,1.,points)
        self.assertEqual(costs[1]["target_floor"],1.)
        self.assertTrue(costs[1]["possible"])
        self.assertTrue(rows[len(PROPOSALS)]["enough"])

    def test_endpoint_collision_retains_credit_identity(self):
        m=Market([0.,1.],[1.,2.**60])
        self.assertEqual(float(m.base),float(m.mean))
        self.assertNotEqual(m.level(m.base),m.level(m.mean))
        self.assertEqual(m.converter(0.,m.base).weight,0.)
        self.assertEqual(m.converter(0.,m.mean).weight,1.)

    def test_analytic_example_discretized(self):
        n=5001
        k=.2
        z=np.linspace(0.,1.,n)
        p=np.full(n,k/(n-1))
        p[0]=.5
        p[-1]=.5-k+k/(n-1)
        m=Market(z,p)
        v=.32
        s=k*v*v
        self.assertAlmostEqual(m.floor(s),v/2.,delta=.001)
        upper=(np.sqrt(v**4+4*v*v)-v*v)/2
        self.assertAlmostEqual(m.floor(s,best=True),upper,delta=.001)

    def test_independent_linear_programs_and_extreme_weights(self):
        m=Market([0.,.13,.7,1.],[.6,.2,.15,.05])
        for t in (.02,.4,.9):
            for s in (m.base,m.mean*.6,m.mean):
                self.assertLess(max(discrepancy(m,t,s).values()),1.e-8)
        skew=Market([0.,.9,1.,1.],[1.e75,1.e75,1.e66,1.e52])
        self.assertAlmostEqual(skew.moment(.8),.8*(1.+1.e-9)/(2.+1.e-9),places=12)
        self.assertGreaterEqual(skew.floor(skew.mean),.9)

    def test_inverse_prices_and_invalid_inputs(self):
        rng=np.random.default_rng(212)
        for _ in range(26):
            m=Market(rng.random(13),rng.uniform(.1,1.,13))
            t=float(rng.random())
            extra=float(rng.random()/10)
            for best in (False,True):
                s=m.needed(t,extra,best)
                if s is None:
                    self.assertGreater(m.cost(t,m.level(m.mean,best),best)+extra,0.)
                else:
                    self.assertLessEqual(m.cost(t,m.level(s,best),best)+extra,1.e-10)
                    if s>m.base+1.e-8:
                        self.assertGreater(m.cost(t,m.level(s-1.e-8,best),best)+extra,-1.e-11)
        for v,p in (([],[]),([.4],[0.]),([1.1],[1.]),([.2],[-1.]),([np.nan],[.5])):
            with self.assertRaises(ValueError):
                Market(v,p)
        with self.assertRaises(ValueError):
            Converter(.2,.7,.3).apply(np.array([1.01]))
        with self.assertRaises(ValueError):
            m.level(2.)
