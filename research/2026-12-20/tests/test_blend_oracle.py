import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.blend_oracle import compress,interval
from experiments.oracle_audit import candidates
from experiments.price_frontier import enrich


def solve_lp(x,y,h,base,goal):
    """Compute the simultaneous margin independently, with a variable per row."""
    n,d = x.shape
    eq = np.r_[np.ones(d),np.zeros(n+1)][None,:]
    c = np.r_[np.zeros(n+d),1.]
    mat = np.block([[x,-np.eye(n),np.zeros((n,1))],
                    [-x,-np.eye(n),np.zeros((n,1))],
                    [np.zeros((2,d)),np.stack((np.ones(n)/n,h/h.sum())),-base[:,None]]])
    result = linprog(c,A_ub=mat,b_ub=np.r_[y,-y,goal+base],A_eq=eq,b_eq=[1.],
                     bounds=[(0.,None)]*(n+d)+[(None,None)],method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    return result.fun


class OracleTests(unittest.TestCase):
    def test_lp_bounds(self):
        rng = np.random.default_rng(207)
        for i in range(24):
            n = 51
            y = rng.uniform(1.,9.,n)
            h = y>=6.
            x = y[:,None]+rng.normal(size=(n,rng.integers(2,13)))
            if not i:
                x = np.maximum(x,y[:,None])
            x[0] = y[0]
            x[1] = y[1]+1.
            if i==1:
                x[:,1:] = x[:,0,None]
            problem,z = compress([(x[:19],y[:19],h[:19]),(x[19:],y[19:],h[19:])])
            err = abs(x-y[:,None])
            costs = np.stack((err.mean(0),err[h].mean(0)))
            base = costs[:,0]
            np.testing.assert_allclose(problem.costs(z),costs-base[:,None],atol=1.e-12)
            a,b = rng.dirichlet(np.ones(x.shape[1]),2)
            law = problem.support(z,a,.2)
            alt = problem.support(z,b,.2)
            self.assertTrue(((law.lower()@b)<=alt.actual+1.e-9).all())
            path = enrich(problem,z,budget=6,maxiter=12)
            for goal in [np.zeros(2),rng.uniform(-.3,.1,2),np.asarray([-.1,-.5])]:
                record = interval(path.risk,path.edge,path.bounds,goal,base)
                exact = solve_lp(x,y,h,base,goal)
                self.assertLessEqual(record["margin_lower"],exact+1.e-7)
                self.assertGreaterEqual(record["margin_upper"],exact-1.e-7)
                fr = record["weight"]
                alpha = (1.-fr)*path.weights[record["witness_i"]]+fr*path.weights[record["witness_j"]]
                actual = abs(np.einsum("ij,j->i",x,alpha)-y)
                rel = (np.array([actual.mean(),actual[h].mean()])-base-goal)/base
                self.assertLessEqual(rel.max(),record["margin_upper"]+1.e-9)

    def test_tie_and_infeasible(self):
        y = np.ones(8)
        h = np.array([True,False]*4)
        x = np.column_stack((y+1.,y-1.))
        problem,z = compress([(x,y,h)])
        e = enrich(problem,z)
        opt = interval(e.risk,e.edge,e.bounds,np.array([-.75,-.75]),np.ones(2))
        self.assertEqual(opt["verdict"],"dominated")
        self.assertAlmostEqual(opt["margin_upper"],-.25)
        bad = interval(e.risk,e.edge,e.bounds,np.array([-2.,-.75]),np.ones(2))
        self.assertEqual(bad["verdict"],"excluded")
        self.assertTrue(np.isinf(bad["high_lower"]))
        self.assertTrue(np.isnan(bad["high_upper"]))
        with self.assertRaises(ValueError):
            compress([(x,y,np.zeros(8,bool))])

    def test_heads(self):
        rng = np.random.default_rng(9)
        x,names = candidates({"mix":rng.random((23,101))},rng.uniform(2.,6.,23),5.,"three")
        self.assertEqual(x.shape,(23,26))
        self.assertEqual(len(set(names)),26)
        with self.assertRaises(ValueError):
            candidates({},x[:,0],5.,"free")
