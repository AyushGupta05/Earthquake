import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import hull_replay as hr
from experiments.fresh_fit import write
from experiments.replay import median
from experiments.replay_identity import file_id


class TestHullFeatures(unittest.TestCase):
    def test_medians(self):
        rng = np.random.default_rng(255)
        bank = rng.lognormal(size=(5, 64, 101)).astype("f2")
        out = {}
        hr.evaluate(bank, out, 7)
        np.testing.assert_array_equal(out["medians"].astype("f4").T, median(bank))
        x = out["features"]
        self.assertTrue((x[:, :, 0] < out["medians"]).all())
        self.assertTrue((x[:, :, 1] > out["medians"]).all())
        self.assertTrue((x[:, :, 3] >= x[:, :, 4]).all())

    def test_plateau_and_atom(self):
        a = np.zeros((2, 101))
        a[0, [35, 55]] = .5
        a[1, 65] = 1.
        q, features = hr.head_features(a, 6)
        np.testing.assert_allclose(q, [3.05, 6.])
        np.testing.assert_allclose(features[:, 2:], [[4., .25, 0.], [6., 1., .5]])

    def test_invalid(self):
        for a in (np.ones((1, 100)), np.zeros((1, 101)), -np.ones((1, 101))):
            with self.assertRaises(ValueError):
                hr.head_features(a, 5)

    def test_recovery(self):
        with tempfile.TemporaryDirectory() as name, patch.object(hr, "PINS", Path(name)):
            root = Path(name)
            tag = "test"
            path = root/"hull"/tag
            path.mkdir(parents=True)
            (root/tag).mkdir()
            np.savez(root/tag/"meta.npz", fold=[1, 2])
            info = dict(tag=tag, protocol=255, fields=list(hr.NAMES), heads=list(hr.HEADS),
                        inputs=dict(files={"meta.npz":file_id(root/tag/"meta.npz")}))
            for key in ("medians", "features"):
                dest = path/(key+".npy")
                np.save(dest, np.arange(12.))
                info[key] = file_id(dest)
            write(path/"run.json", info)
            write(root/(tag+".json"), info)
            m, _ = hr.checked_output(root, tag)
            np.testing.assert_array_equal(m, np.arange(12.))
            np.save(path/"medians.npy", np.arange(13.))
            with self.assertRaises(ValueError):
                hr.checked_output(root, tag)


if __name__ == "__main__":
    unittest.main()
