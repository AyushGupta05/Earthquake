from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from experiments.seed_precision import divergence, radii, selected, tree_mean


class Precision(unittest.TestCase):
    def setUp(self):
        self.forest = SimpleNamespace(k=2, root=[0, 5], base=.5,
            table=[(0, .6, 1, 4), (0, .2, 2, 3), (-1, 10., 0, 0), (-1, 1., 0, 0),
                   (-1, -1., 0, 0), (1, .3, 6, 7), (-1, 3., 0, 0), (-1, 0., 0, 0)])

    def test_same_dimension_is_conditioned_twice(self):
        mean = tree_mean(self.forest, [.5, .5], [.5, .5])
        self.assertAlmostEqual(mean, .5+.2*10+.4*1.-.4+.3*3.)
        self.assertAlmostEqual(tree_mean(self.forest, [.2, .3], [0., 0.]), 13.5)
        self.assertAlmostEqual(tree_mean(self.forest, [.3, .3], [.1, 0.]), 4.5)
        with self.assertRaises(ValueError):
            tree_mean(self.forest, [.5, .5], [-.1, .1])

    def test_exhaustive_boxes(self):
        for lo, hi in [(-1., .95), (.3, 1.), (.05, .275), (.7, .9)]:
            cuts = np.unique(np.clip([lo, .2, .3, .6, hi], lo, hi))
            expected = 0.
            for x, dx in zip(cuts, np.diff(cuts)):
                for y, dy in zip(cuts, np.diff(cuts)):
                    a, b = x+dx/2, y+dy/2
                    value = .5+(10. if a <= .2 else 1. if a <= .6 else -1.)+3.*(b <= .3)
                    expected += value*dx*dy/(hi-lo)**2
            result = tree_mean(self.forest, np.full(2, (lo+hi)/2), np.full(2, (hi-lo)/2))
            self.assertAlmostEqual(expected, result)
        self.assertEqual(divergence(self.forest, [.2, .3], [.21, .31]), [0, 1])
        self.assertEqual(divergence(self.forest, [.2, .3], [.8, .1]), [0])

    def test_selection_is_by_fold_and_deadline(self):
        logs = pd.DataFrame(dict(fold=[2]*9, seconds=np.repeat([1, 3, 5], 3),
                                 ABE=[.1, .1, 0., .1, .4, .3, .2, .1, .9]))
        out = list(selected(logs, 2, 48))
        self.assertEqual([row[-1] for row in out], [.1, .4, .9])
        self.assertEqual(len({row[2] for row in out}), 3)
        with self.assertRaises(ValueError):
            list(selected(logs.iloc[:-1], 2, 48))
        r = radii(np.arange(19.))
        np.testing.assert_array_equal(r[9:11], [.001, .001])
        self.assertTrue((r[11:] == 0.).all())
