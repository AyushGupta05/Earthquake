import unittest

import numpy as np

from experiments.pair_bounds import bounds, rectangles, regret
from experiments.pair_checks import check, direct, instances


class TestSharpBounds(unittest.TestCase):
    def test_overlap_forced(self):
        x = bounds([0,0],[1,2],[7,0],[0,3])
        # Failure to use a different sequence is inevitable. The less common
        # station must be paired with the dominant one.
        self.assertAlmostEqual(x.low.c,.3)
        self.assertAlmostEqual(x.high.c,.3)
        self.assertAlmostEqual(regret(x.good,.3,.3)["minimax"],1.)
        y = bounds([0,0],[1,1],[7,0],[0,3])
        self.assertAlmostEqual(y.low.c,0.)
        self.assertAlmostEqual(y.high.c,.3)

    def test_parity_and_rectangle(self):
        g = instances(0,13)
        _,*four = next(g)
        _,*six = next(g)
        self.assertEqual(bounds(*four).high.c,0.)
        y = bounds(*six)
        self.assertAlmostEqual(y.high.c,.4)
        self.assertGreaterEqual(y.high.cuts,1)
        c = np.array([[0,0],[0,1],[1,0],[1,1],[2,2],[3,3]])
        a = np.array([[.15,0,0,.15,.2,0],[0,.15,.15,0,0,.2]])
        self.assertEqual(rectangles(c,a,.5),[(0,3,1,2)])

    def test_agreement_identity(self):
        h = .78
        val = regret(h,.03,.19)
        for x in (.03,.19):
            g = (h-x)/(h-x+2*(1.-h-x))
            self.assertAlmostEqual((h-x+2.*(1.-h-x))*(g-val["minimax"])**2,
                                   val["regret"])
        self.assertLessEqual(val["regret"],val["independent_regret"])
        self.assertEqual(regret(.5,.5,.5)["regret"],0.)
        self.assertEqual(regret(0.,0.,0.)["minimax"],0.)
        self.assertEqual(regret(1.,0.,0.)["minimax"],1.)

    def test_invariant_to_equivalent_atoms(self):
        a = ([0,0,1,2],[1,1,0,2],[4,1,1,2],[2,0,1,3])
        q = bounds(*a)
        s = bounds(["a","b","c"],["y","z","x"],[5,1,2],[2,1,3])
        np.testing.assert_allclose([q.low.c,q.high.c],[s.low.c,s.high.c],atol=1.e-10)
        np.testing.assert_allclose([q.low.c,q.high.c],direct(*a),atol=1.e-10)

    def test_numerical_small_cases(self):
        table = check(14,8258)
        self.assertLess(table.gap.max(),1.e-8)
        self.assertLess(table.search_error.max(),1.e-9)

    def test_errors(self):
        for identity in (([0],[0],[1],[-1]),([0],[0],[0],[0]),([0],[0],[np.nan],[1]),
                         ([0,2],[0],[1],[2])):
            with self.assertRaises(ValueError):
                bounds(*identity)
        for args in ((.6,0.,.41),(.5,.3,.2),(-.4,0,0),(.3,0,.1,-1)):
            with self.assertRaises(ValueError):
                regret(*args)


if __name__ == "__main__":
    unittest.main()
