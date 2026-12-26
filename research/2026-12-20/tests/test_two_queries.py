import unittest

import numpy as np

from experiments.report_grid import cell_grid, cell_error
from experiments.two_queries import budgets, gap, next_query, optimal, right_hard, both_hard
from experiments.two_query_checks import trial, continuation, one_step


class SequentialTests(unittest.TestCase):
    def test_symmetric_start(self):
        x, d = optimal()
        self.assertAlmostEqual(x, .343142750944366, 13)
        self.assertAlmostEqual(d, .092675056764826, 13)
        self.assertAlmostEqual(both_hard(x).value, right_hard(x).value, 13)
        self.assertAlmostEqual(right_hard(1./3.).value, 2./21., 13)
        self.assertAlmostEqual(both_hard(.5).value, .125)
        fixed = 2.*cell_error(cell_grid(2, .5), .5)
        self.assertTrue(d < fixed < .125)
        for choice in (right_hard, both_hard):
            reply = choice(x)
            ask, value = next_query(x, reply.pair())
            self.assertAlmostEqual(value, d)
            self.assertTrue(0. < ask < 1. and ask != x)

    def test_allocation_and_replies(self):
        rng = np.random.default_rng(232)
        for x in (.01, .295, .313, .343, .399, .5):
            trial(x, 24)
            for _ in range(8):
                p, s, _ = rng.dirichlet([.75]*3)
                pair = (p*x/(1.-x), s)
                (u, l), (r, v) = budgets(x, pair)
                self.assertAlmostEqual(l-r, 2.*x-1.)
                self.assertAlmostEqual((1.-x)*u+l+x*v, x)
                nxt, loss = next_query(x, pair)
                mirrored, cost = next_query(1.-x, pair[::-1])
                self.assertAlmostEqual(nxt, 1.-mirrored)
                self.assertAlmostEqual(cost, loss)
                self.assertAlmostEqual(loss, continuation(x, *pair))
                self.assertLessEqual(loss, max(right_hard(x).value, both_hard(x).value)+1.e-11)

    def test_first_call_general(self):
        for left, right in [(1., 1.), (2., 7.), (0., 1.), (100., .01), (.003, 2.)]:
            z = left/(left+right)
            first = cell_grid(1, z)
            risk = (left+right)*cell_error(first, z)
            self.assertAlmostEqual(float(one_step(left, right)), risk, 13)
            self.assertLessEqual(risk, gap(left, right))
        self.assertEqual(gap(0., 0.), 0.)
        self.assertEqual(next_query(.5, (0., 0.))[1], 0.)

    def test_invalid_answers(self):
        for u in (-1., 0., .51, 1., np.nan):
            with self.assertRaises(ValueError):
                both_hard(u)
        for point in ((.9, .5), (.3, 1.), (0., -.01), (.1, np.nan)):
            with self.assertRaises(ValueError):
                next_query(.2, point)


if __name__ == "__main__":
    unittest.main()
