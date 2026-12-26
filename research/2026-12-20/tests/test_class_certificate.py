import ast
import unittest
from itertools import product

import numpy as np

from experiments.class_certificate import (GRIDS, certificate, grid_bank, inequalities,
                                              objectives, optimal_sets, predicted, verified)
from experiments.class_enumeration import audit


class ClassCertificateTest(unittest.TestCase):
    def test_ranges_and_special_cases(self):
        for grid, count in zip(GRIDS, (12, 29, 17, 26)):
            coords, bits, masks, expected, limits = grid_bank(grid)
            self.assertEqual(len(masks), 2**(len(grid)**2)-1)
            self.assertEqual(expected.sum(), count)
            for ix in np.linspace(0, len(masks)-1, 7, dtype=int):
                rows = coords[(masks[ix] & bits) != 0]
                np.testing.assert_array_equal(limits[masks[ix], :, 0], rows.min(0))
                np.testing.assert_array_equal(limits[masks[ix], :, 1], rows.max(0))
        self.assertTrue(predicted((0, 1, 2), {(0, 0), (0, 2), (2, 2)}))
        self.assertFalse(predicted((0, 1, 3), {(0, 0), (0, 3), (3, 3)}))
        self.assertFalse(predicted((0, 1, 2), {(0, 0), (0, 1), (0, 2), (2, 2)}))

    def test_counterexample_and_tied_law(self):
        grid = (0, 1, 2)
        c, bits, _, _, _ = grid_bank(grid)
        order = int(bits[c[:, 0] <= c[:, 1]].sum())
        menu = ((1, 20), (2, 70), (2, 180))
        cost = objectives(grid, c, ((1, 2, 0), (6, 0, 1)), menu)
        wins = optimal_sets(bits, np.array([order]), cost)
        np.testing.assert_array_equal(wins, [[1, 32, 32]])
        pattern = (0, 0, 1, 1, 1, 1)
        z = certificate(grid, menu, pattern)
        A = inequalities(grid, menu, np.array(pattern).reshape(-1, 2))
        self.assertTrue(verified(A, z))
        self.assertFalse(verified(A, [0]*len(z)))
        self.assertIsNone(certificate(grid, menu, (0, 1, 1, 1, 1, 2)))
        with self.assertRaises(ValueError):
            objectives(grid, c, ((0, 0, 0), (0, 0, 0)), menu)

    def test_bank_and_integer_proofs_without_solver(self):
        for grid in GRIDS[:3]:
            result, examples, remaining = audit(grid)
            self.assertFalse(len(remaining))
            self.assertEqual(int(result.iloc[-1].unresolved), 0)
            self.assertGreater(len(examples), 0)
            for example in examples.itertuples(index=False):
                pairs = [pair for k, pair in enumerate(product(grid, repeat=2))
                         if example.mask & (1 << k)]
                law = ast.literal_eval(example.law)
                menu = ast.literal_eval(example.menu)
                weights = ast.literal_eval(example.multipliers)
                bounds = []
                for s, p in menu:
                    costs = [sum(law[i][j]*(p if y >= s else 10)*abs(pair[i]-y)
                                 for i in (0, 1) for j, y in enumerate(grid)) for pair in pairs]
                    best = [pair[example.axis] for pair, obj in zip(pairs, costs)
                            if obj == min(costs)]
                    bounds.append((min(best), max(best)))
                self.assertEqual(np.asarray(bounds).ravel().tolist(), ast.literal_eval(example.interval))
                # Include non-grid atoms on the left, right and inside all gaps.
                for atom in np.arange(-.5, max(grid)+1., .5):
                    proof = 0
                    for j, ((s, p), (lo, hi)) in enumerate(zip(menu, bounds)):
                        factor = p if atom >= s else 10
                        proof += weights[j]*factor*(1 if atom < lo else -1)
                        proof += weights[j+len(menu)]*factor*(1 if atom > hi else -1)
                    self.assertGreater(proof, 0)
