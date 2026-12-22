import unittest

import numpy as np

from experiments.interval_tail import solve
from experiments.interval_tail_checks import finite, relaxed, timing, trial


class IntervalAudit(unittest.TestCase):
    def test_small_grid(self):
        a, b, l, u = np.array([[0, 1, 2], [2, 1, 1], [1, -1, -2], [1, 2, 1]])
        w = np.array([[.3, .2, .5], [.8, .1, .1]])
        x = a, b, l, u, w, .2, .8
        actual = solve(*x).value
        self.assertAlmostEqual(relaxed(*x), actual)
        value, corners, count = finite(*x)
        self.assertEqual(count, 16)
        self.assertAlmostEqual(actual, value)
        self.assertLessEqual(corners, value)

    def test_replay(self):
        for j in range(10):
            result = trial(j, 8, 4)
            self.assertLess(result["error"], 1.e-9)
            self.assertLessEqual(result["populations_used"], 2)
        rows = list(timing(12, 2))
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0]["value"], rows[1]["replay"])
