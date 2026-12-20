import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.rank_budget import (
    achieved,budget,checked_order,competitive,fill,harmonic_bound,prefix_oracles,rate_oracle)


def independent(plan,priority):
    # Each group chooses a convex combination of knots. This LP knows nothing
    # about the greedy order or how the costs were turned into pieces.
    m,k = plan.gain.shape
    order = np.argsort(-priority,kind="stable")
    order = order[plan.mass[order]>0.]
    equality = np.repeat(np.eye(m),k,axis=1)
    cost = -(plan.mass[:,None]*plan.gain).ravel()
    limit = [plan.limit-plan.best]
    weights = (plan.mass[:,None]*plan.knots).ravel()
    nest,oracle = [],[]
    demand = np.zeros(m*k)
    for i in order:
        demand[i*k:i*k+k] = weights[i*k:i*k+k]
        nest.append(demand.copy())
        sol = linprog(-demand,A_ub=cost[None],b_ub=limit,A_eq=equality,b_eq=np.ones(m),
                      method="highs")
        assert sol.success
        oracle.append(-sol.fun)
    opt = linprog(np.r_[np.zeros(m*k),-1.],
                  A_ub=np.column_stack([np.vstack([cost,-np.array(nest)]),[0.,*oracle]]),
                  b_ub=np.r_[limit,np.zeros(len(order))],
                  A_eq=np.column_stack([equality,np.zeros(m)]),b_eq=np.ones(m),
                  bounds=(0,1),method="highs")
    assert opt.success
    return np.array(oracle),-opt.fun


class RankTests(unittest.TestCase):
    def test_randomized_competition(self):
        rng = np.random.default_rng(7719)
        self.assertEqual(harmonic_bound(np.zeros(4)),1.)
        for rep in range(48):
            m = int(rng.integers(2,10))
            mass = rng.uniform(.1,1.,size=m)
            if rep%5==0:
                mass[0] = 0
            x = np.linspace(0.,1.,rng.integers(3,11))
            y = rng.uniform(.05,.95,(m,len(x)))*x
            # Make the first active group ineligible for zero-cost improvement.
            y[-1] *= .19
            scores = rng.random(m)
            plan = budget(x,y,mass,rng.uniform(0,1.))
            out = competitive(plan,scores)
            v,ref = independent(plan,scores)
            np.testing.assert_allclose(out.oracles,v,atol=1.e-7)
            self.assertAlmostEqual(ref,out.certified,places=6)
            self.assertLessEqual(plan.cost(out.step),plan.limit+1.e-9)
            self.assertGreaterEqual(out.certified+1.e-6,out.harmonic)
            for _ in range(15):
                q = np.zeros(m)
                q[out.order] = np.sort(rng.uniform(0.,1.,len(out.order)))[::-1]
                best = rate_oracle(plan,q)
                self.assertGreaterEqual((mass*q)@out.step+1.e-9,out.certified*((mass*q)@best))
                self.assertGreaterEqual((mass*q)@best+1.e-9,(mass*q)@out.step)
                self.assertGreaterEqual(out.certified+1.e-8,achieved(plan,out.order,v,best))

    def test_sharp_harmonic_bound(self):
        # Supply a fixed external budget, no free improvement, arbitrary slopes.
        for maxima in ([.2,.4,.6,1.],[1.,1.,1.],[.01,.06,.5,1.,1.8]):
            a = np.array(maxima)
            cap = .5*a[0]
            slope = cap/a
            plan = budget([0.,1.],np.column_stack([np.zeros(len(a)),(1.-slope)/2]),a,0.)
            plan.limit = cap
            out = competitive(plan,-np.arange(len(a)))
            self.assertAlmostEqual(out.certified,harmonic_bound(a),places=7)
            np.testing.assert_allclose(out.oracles,a,atol=1.e-9)
            np.testing.assert_allclose(np.cumsum(out.step*a),a*out.certified,atol=1.e-9)

    def test_edge_cases(self):
        for mass in ([0.,0.],[2.,0.],[.1,.2]):
            plan = budget([0,.5,1.],[[0,0,0],[0,0,0]],mass,0.)
            v = competitive(plan,[2.,1.])
            np.testing.assert_array_equal(v.step,[0.,0.])
            self.assertAlmostEqual(v.certified,1.)
        plan = budget([0,.5,1.],[[0,.5,1],[0,.25,.5]],[1.,2.],.25)
        self.assertTrue(np.isinf(fill(plan,[0,1],[2.,3.])[0]))
        np.testing.assert_allclose(competitive(plan,[2.,2.]).step,[1.,1.])
        with self.assertRaises(ValueError):
            checked_order(plan,[np.inf,1.])
        with self.assertRaises(ValueError):
            rate_oracle(plan,[1.,-1.])
        with self.assertRaises(ValueError):
            budget([0,1],[[0,1]],[-1.],.5)

    def test_prefix_exchange(self):
        # The second prefix should use remaining cheap mass in the first group.
        plan = budget([0.,1.],[[0.,.4],[0.,.1]],[.7,.3],0.)
        plan.limit = .14
        cost,step = fill(plan,[0,1],[.4,.7])
        np.testing.assert_allclose(step,[1.,0.])
        self.assertAlmostEqual(cost,.14)
        np.testing.assert_allclose(prefix_oracles(plan,[0,1]),[.7,.7])


if __name__=="__main__":
    unittest.main()
