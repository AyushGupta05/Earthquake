from unittest import TestCase

import numpy as np

from experiments.assignment_gains import gain
from experiments.excess_gains import marked, tables, RULES
from experiments.menu_sampling import representatives
from experiments.projection import UniformBins


class TablesTest(TestCase):
    def test_equivalent_observations_and_uniform_origins(self):
        rng = np.random.default_rng(166)
        n = 43
        law = UniformBins(rng.random((n, 16)))
        q, y = rng.normal(size=(n, 7)), rng.normal(size=n)
        w = rng.uniform(.2, 1., n)
        w /= w.mean()
        result, logs = tables(law, q, y, .3, np.arange(n), w, [152, 1], [166, 1])
        self.assertEqual(set(result), set(RULES))
        self.assertEqual(len(logs), 1)
        np.testing.assert_allclose(result["initial"], gain(y, w, q, .3))
        small, _ = tables(law, q, y, .3, np.arange(n), w, [152, 1], [166, 1], full=False)
        for key in small:
            np.testing.assert_allclose(small[key], result[key])
        pos = []
        for seed in range(32):
            states, j = marked(law, q, y, w, .3, [166, seed], length=4)
            self.assertEqual(states.shape, (4, 2, 7))
            np.testing.assert_allclose(states[j], result["initial"], atol=1.e-12)
            pos.append(j)
        self.assertEqual(len(set(pos)), 4)

    def test_duplicate_inputs_and_absent_high_support(self):
        rng = np.random.default_rng(167)
        n = 24
        q, y = rng.uniform(-1., .5, size=(n, 6)), rng.uniform(-2., .5, n)
        w = rng.uniform(.3, 2., n)
        law = UniformBins(rng.random((n, 14)))
        group = np.arange(n)//2
        z, logs = tables(law, q, y, 5., group, w, [151], [165])
        self.assertEqual(len(logs), 4)
        expected = np.mean([gain(y[ix], v, q[ix], 5.) for ix, v, _ in
                            representatives(group, w, [151])], axis=0)
        np.testing.assert_allclose(z["initial"], expected)
        for x in z.values():
            np.testing.assert_array_equal(x[1], 0.)
        z, logs = tables(law, q, y, .1, np.zeros(n), w, [151], [165])
        self.assertTrue(logs[0]["fallback"])
        for x in z.values():
            np.testing.assert_allclose(x, gain(y, w, q, .1))
