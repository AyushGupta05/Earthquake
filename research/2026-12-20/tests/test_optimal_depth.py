from itertools import combinations
import unittest
import numpy as np

from experiments.gate_layers import Circuit
from experiments.gate_schedule import layers, times, violation
from experiments.optimal_depth import bound, optimal, crossing, count_tight
from experiments.price_core import Market
from experiments.price_frontier import endpoints
from experiments.projection import UniformBins


class OptimalDepth(unittest.TestCase):
    def test_counts_without_bound(self):
        self.assertEqual([count_tight(n) for n in range(1,13)],[1,1,0,2,0,0,0,2304,0,0,0,0])

    def test_reversal(self):
        for n in range(1,38):
            r = times(n,crossing(n))
            for i,j,k in combinations(range(n),3):
                self.assertTrue(r[i,j]<r[i,k]<r[j,k] or r[j,k]<r[i,k]<r[i,j])
            s = layers(n,"optimal")
            self.assertIsNone(violation(n,s))
            self.assertEqual(len(s),bound(n))
            self.assertEqual(bound(n),n-1 if n in (1,2,4,8,16,32) else n)
        for fn in (bound,optimal,count_tight,crossing):
            with self.assertRaises(ValueError):
                fn(0)

    def test_costs(self):
        rng = np.random.default_rng(555)
        m = Market(UniformBins(rng.random((70,101))),5.,rng.uniform(4.,7.,70),rng.random(70))
        for d in (1,2,3,4,7,8,10):
            x = rng.uniform(2.,9.,(70,d))
            edge = np.r_[0.,np.sort(rng.random(d-1)),1.]
            gate = Circuit(m,x,edge,"optimal")
            self.assertEqual(len(gate.blocks),bound(d))
            self.assertLessEqual(endpoints(m.costs(gate.predict(x))-m.costs(x),edge).max(),1.e-9)
            u = rng.normal(4.,4.,(15,d))
            np.testing.assert_allclose(gate.predict(u),gate.parallel(u),atol=1.e-12,rtol=0.)
            self.assertTrue((np.diff(gate.predict(u),axis=1)>=-1.e-11).all())
