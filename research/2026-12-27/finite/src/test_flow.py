import itertools
import unittest
import numpy as np

from directional import transport
from shuffled import count_costs
from flow import law, solve


class Transport(unittest.TestCase):
    def test_small_probabilities(self):
        x = [[0], [1]]
        for p, q, value in [
                ([0., 1.], [1e-11, 1-1e-11], 1e-11),
                ([1e-11, 1-1e-11], [2e-11, 1-2e-11], 1e-11),
                ([1-1e-14, 1e-14], [1., 0.], 1e-14),
                ([1., 1e-200], [1., 0.], 1e-200)]:
            result, plan = transport(1, x, p, x, q)
            self.assertEqual(result, value)
            self.assertTrue(np.all(plan >= 0))
            np.testing.assert_allclose(plan.sum(1), p, atol=0, rtol=1e-14)
            np.testing.assert_allclose(plan.sum(0), q, atol=0, rtol=1e-14)
            self.assertEqual(count_costs(x, p, x, q), (0., value, value))

    def test_integer_valued_float_counts(self):
        value, _ = transport(3, [[1.]], [1.], np.array([[2.]]), [1.])
        self.assertAlmostEqual(value, 1/np.sqrt(2))
        with self.assertRaises(ValueError):
            transport(3, [[1]], [1.], [[2.2]], [1.])

    def test_reverse_arcs(self):
        x = [[0], [1]]
        _, p = law(x, [.5, .5])
        value, plan = solve(p, p, [[1, 2], [2, 10]])
        self.assertEqual(value, 2.)
        np.testing.assert_array_equal(plan, [[0., .5], [.5, 0.]])

    def test_rectangles(self):
        # Every integral coupling of these rational masses has a realization
        # by a permutation of the five individual tokens.
        _, p = law([[0], [1], [2]], [.4, .2, .4])
        _, q = law([[0], [1]], [.6, .4])
        for weights in itertools.product(range(3), repeat=6):
            w = np.reshape(weights, (3, 2))
            opt = min(sum(w[i, j] for i, j in zip([0, 0, 1, 2, 2], cols))
                      for cols in set(itertools.permutations([0, 0, 0, 1, 1])))
            self.assertEqual(solve(p, q, w)[0], opt/5)

    def test_invalid(self):
        for z in [-1, float('nan'), .2, 2**53]:
            with self.assertRaises(ValueError):
                law([[z]], [1])
        for p in [[-1, 2], [float('inf'), 0], [.5, .4], [1]]:
            with self.assertRaises(ValueError):
                law([[0], [1]], p)
