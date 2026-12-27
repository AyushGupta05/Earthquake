"""Physical invariants and input integrity for the new single-record views."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments import wave_features as wf


class TestPrefix(unittest.TestCase):
    def test_gain_frame_dc_and_batch(self):
        rng = np.random.default_rng(137)
        acc = np.array([True, False] * 5)
        for length in (100, 300, 500):
            x = rng.normal(size=(10, 3, length))
            x[6] = 0.
            rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            rot[0] *= -1
            y = np.einsum("ab,nbt->nat", rot, x) * np.geomspace(.002, 140., len(x))[:, None, None]
            y += np.arange(3)[None, :, None]
            z = wf.shape(x, acc)
            self.assertEqual(z.shape, (len(x), len(set(wf.NAMES))))
            np.testing.assert_array_equal(z[6], 0.)
            np.testing.assert_allclose(z, wf.shape(y, acc), rtol=1.e-6, atol=1.e-6)
            np.testing.assert_array_equal(z[:2], wf.shape(x[:2], acc[:2]))

    def test_polarization(self):
        # Orthogonal linear polarizations, then a repeated polarization.
        field = np.zeros((1, 3, 100))
        for i in range(4):
            field[0, i % 3, i*25:i*25+25] = 1
        stats, gram, energy, total = wf.block_stats(field, 4, wf.LAGS)
        np.testing.assert_array_equal(stats[2], 1.)
        np.testing.assert_array_equal(stats[3], 0.)
        np.testing.assert_allclose(stats[4:], 1.)
        self.assertEqual((gram[0, 0] * gram[0, 1]).sum(), 0.)
        self.assertEqual((gram[0, 0] * gram[0, 3]).sum(), 1.)
        np.testing.assert_array_equal(energy, 1.)
        np.testing.assert_array_equal(total, 100.)

    def test_temporal_tokens(self):
        from experiments.wave_tokens import tokens, NAMES
        rng = np.random.default_rng(888)
        for length in (100, 300, 500):
            x = rng.normal(size=(7, 3, length))
            x[0] = 0.
            acc = np.array([False, True, False, True, False, True, True])
            v = tokens(x, acc)
            self.assertEqual(v.shape, (len(x), length//10, len(NAMES)))
            np.testing.assert_array_equal(v[0], 0.)
            np.testing.assert_allclose(v[1:, -1, -1], 1.)
            self.assertTrue((np.diff(v[..., -1], axis=1) >= 0.).all())
            np.testing.assert_allclose(v, tokens(x[:, ::-1] * .03, acc), atol=1.e-6)
            np.testing.assert_array_equal(v[2:4], tokens(x[2:4], acc[2:4]))

    def test_prefix_and_order(self):
        arr = np.random.default_rng(20).normal(size=(8, 3, 500))
        f = np.arange(1, 25).reshape(8, 3)
        ids = np.array([6, 0, 3])
        acc = np.array([False, True, False])

        def read(rows, seconds):
            return arr[rows, :, :100*seconds]

        a = wf.prefix(read, ids, 1, f)
        np.testing.assert_array_equal(a, arr[ids, :, :100] * f[ids, :, None])
        arr[..., 100:] = np.nan
        np.testing.assert_array_equal(wf.shape(a, acc), wf.shape(wf.prefix(read, ids, 1, f), acc))
        with self.assertRaises(ValueError):
            wf.prefix(lambda ix, d: arr[ix], ids, 1, f)
        with self.assertRaises(ValueError):
            wf.shape(arr[ids], acc)
        with self.assertRaises(ValueError):
            wf.shape(a[:, :, :80], acc)

    def test_cache(self):
        with TemporaryDirectory() as tmp:
            p = wf.path(Path(tmp), "chile", 1)
            p.parent.mkdir(parents=True)
            dims = (20, 3)
            names = ["x", "y", "z"]
            np.save(p, np.zeros(dims, "f4"))
            m = dict(stem=p.stem, shape=dims, names=names, checked=20, inputs={"test": "v1"},
                     sha256=wf.file_id(p), builder=wf.implementation())
            p.with_suffix(".json").write_text(json.dumps(m))
            wf.checked(p, dims, m["inputs"], names)
            p.with_suffix(".json").write_text(json.dumps({**m, "builder": "old"}))
            with self.assertRaises(ValueError):
                wf.checked(p, dims, m["inputs"], names)
            p.with_suffix(".json").write_text(json.dumps(m))
            for inputs, cols in (({}, names), (m["inputs"], names[::-1])):
                with self.assertRaises(ValueError):
                    wf.checked(p, dims, inputs, cols)
            np.save(p, np.ones(dims, "f4"))
            with self.assertRaises(ValueError):
                wf.checked(p, dims, m["inputs"], names)


if __name__ == "__main__":
    unittest.main()
