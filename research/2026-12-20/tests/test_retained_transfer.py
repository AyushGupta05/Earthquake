from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.compact import filename
from experiments.fresh_fit import write
from experiments.replay import DURATIONS
from experiments.replay_identity import file_id
from experiments.retained import Curve
from experiments.retained_policy import CONFIG, FITTED
from experiments.retained_transfer import TAG, direct, issue, source


def curves():
    values = {}
    for name in FITTED:
        x = CONFIG.get(name, CONFIG["P122"]).grid()
        values[name] = Curve(x, .625*x)
    return values


class TransferTests(unittest.TestCase):
    def test_receipts(self):
        with tempfile.TemporaryDirectory() as p:
            base = Path(p)
            model = filename(base, TAG, 0)
            model.write_bytes(b"owner")
            identity = dict(catalogue=TAG, scale="archive", models=15, fold=0, seconds=3,
                            source=file_id(model))
            folder = base/TAG/"retained_15_archive"
            folder.mkdir(parents=True)
            policy = folder/"f0_3.json"
            write(policy, dict(identity=identity, threshold=5.,
                               profiles={k: v.export() for k, v in curves().items()}))
            out = base/"retained/15/archive"
            out.mkdir(parents=True)
            pd.DataFrame([dict(**identity, method=k, guaranteed=.625, sha256=file_id(policy))
                          for k in CONFIG]).to_csv(out/(TAG+"_design.csv"), index=False)
            _, log = source(base, base, 0, 3)
            self.assertAlmostEqual(log["guaranteed"], .625)
            model.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                source(base, base, 0, 3)

    def test_transfer_and_missing_cells(self):
        r = np.array([[2., 3., 4.], [3., 4.2, 4.4], [4.5, 4.9, 5.5]])
        out, _ = issue({d: curves() for d in DURATIONS}, r, r+1.)
        flags = np.zeros((3, 3), bool)
        meta = dict(mag=np.array([2., 4.5, 6.]), weight=np.array([1., .4, 2.]),
                    lag=np.ones(3), identical=flags, zero=flags, year=np.full(3, 2019),
                    shared=np.array([False, False, True]))
        data = pd.DataFrame(direct(meta, r, out, dict.fromkeys(DURATIONS, .625)))
        m5 = data[data.threshold == 5]
        self.assertTrue(m5[m5.population == "clean"].point_pass.isna().all())
        np.testing.assert_allclose(m5.achieved, m5.available*.625)
        self.assertTrue(data[data.threshold == 4].floor.isna().all())
        with self.assertRaises(ArithmeticError):
            list(direct(meta, r, out, dict.fromkeys(DURATIONS, .8)))
