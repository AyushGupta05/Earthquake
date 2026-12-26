from itertools import combinations
import unittest
import numpy as np

from experiments.gate_schedule import layers,violation,adversary,exhaustive
from experiments.gate_layers import Circuit
from experiments.price_core import Market
from experiments.price_frontier import endpoints
from experiments.projection import UniformBins
from experiments.uncross import uncross


class Layers(unittest.TestCase):
    def test_witness(self):
        self.assertEqual(exhaustive(3),(6,4))
        self.assertEqual(exhaustive(4),(720,176))
        schedule = (((0,1),),((1,2),))
        self.assertEqual(violation(3,schedule),(0,2))
        x,bits,y = adversary(3,schedule)
        self.assertGreater(y[0],y[2])
        with self.assertRaises(ValueError):
            violation(3,(((0,1),(1,2)),))
        with self.assertRaises(ValueError):
            violation(3,(((0,1),),((0,1),)))

    def test_depth(self):
        for n in range(1,66):
            for spec in ("split","gap","xor"):
                a = layers(n,spec)
                self.assertIsNone(violation(n,a))
                self.assertEqual(sorted(k for block in a for k in block),list(combinations(range(n),2)))
                self.assertGreaterEqual(len(a),n-1+int(bool(n&(n-1))))
                if spec=="split":
                    self.assertEqual(len(a),n-1+(n-1).bit_length()-(n-1).bit_count())

    def test_reference_and_novel_rows(self):
        rng = np.random.default_rng(346)
        n = 220
        for d in (1,2,7,14):
            x = rng.normal(5.,2.,(n,d))
            law = UniformBins(rng.random((n,101)))
            m = Market(law,5.,rng.uniform(2.,8.,n),rng.random(n))
            edge = np.r_[0.,np.sort(rng.random(d-1)),1.]
            if d>=2:
                edge[-2] = 1.
            old,gate,_ = uncross(m,x,edge,True)
            for spec in ("split","gap","xor"):
                a = Circuit(m,x,edge,spec)
                if spec=="gap":
                    np.testing.assert_array_equal(old,a.calibration)
                    np.testing.assert_array_equal(gate.weights,a.weights)
                nn = rng.uniform(-1.,11.,(n,d))
                z = a.predict(nn)
                np.testing.assert_allclose(z,a.parallel(nn),rtol=0.,atol=1.e-12)
                self.assertTrue((np.diff(z,axis=1)>=-1.e-11).all())
                self.assertLessEqual(endpoints(m.costs(a.predict(x))-m.costs(x),edge).max(),1.e-9)
