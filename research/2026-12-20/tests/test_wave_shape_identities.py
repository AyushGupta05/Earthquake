"""Identities for fixed second moments. These tests add no forecast or fitted parameters."""
import unittest
import numpy as np

from experiments import wave_features as features


class ShapeIdentities(unittest.TestCase):
    def test_trace_polynomial_and_range(self):
        rng = np.random.default_rng(23061)
        for n in (100, 300, 500):
            v = rng.normal(size=(34, 3, n))
            v[:2, 1:, :] = 0.
            v[0] = 0.
            v[2, 2, :] = 0.
            stats, gram, _, _ = features.block_stats(v, 4, features.LAGS)
            purity, volume = stats[2], stats[3]
            eig, vec = np.linalg.eigh(gram)
            # A silent block has trace zero. Else trace one determines the first coefficient.
            coeff = eig**3-eig**2+.5*(1.-purity[..., None])*eig-volume[..., None]/27
            np.testing.assert_allclose(coeff[1:], 0., atol=2.e-14, rtol=0.)
            np.testing.assert_allclose((eig**2).sum(-1), purity, atol=1.e-14)
            np.testing.assert_allclose(27*eig.prod(-1), volume, atol=1.e-14)
            np.testing.assert_equal(gram[0], np.zeros((4, 3, 3)))
            for a, b in features.PAIRS:
                alignment = np.einsum("nij,nij->n", gram[:, a], gram[:, b])
                orbit = np.einsum("nki,nkj->nij", vec[:, a], vec[:, b])
                via_eig = np.einsum("ni,nj,nij->n", eig[:, a], eig[:, b], orbit**2)
                np.testing.assert_allclose(via_eig, alignment, atol=1.e-14)
                lo = (eig[:, a]*eig[:, b, ::-1]).sum(-1)
                hi = (eig[:, a]*eig[:, b]).sum(-1)
                self.assertTrue(np.all(lo-1.e-14 <= alignment))
                self.assertTrue(np.all(alignment <= hi+1.e-14))

    def test_constant_spectrum_and_rotated_axis(self):
        rng = np.random.default_rng(11342)
        x = np.zeros((2, 3, 100))
        x[:, 0] = rng.normal(size=100)
        x[1, 1, 25:50] = x[1, 0, 25:50]
        x[1, 0, 25:50] = 0.
        stats, gram, _, _ = features.block_stats(x, 4, features.LAGS)
        for a in stats:
            np.testing.assert_allclose(a[0], a[1], atol=1.e-12)
        np.testing.assert_allclose(np.einsum("nij,nij->n", gram[:, 0], gram[:, 1]), [1., 0.])
