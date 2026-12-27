"""Independent checks of pairing and pilot-training support statistics."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from experiments import wave_support as audit, wave_design as wd


class TestSupport(unittest.TestCase):
    def test_fraction_broken(self):
        data = SimpleNamespace(event=np.repeat(np.arange(4), 4), station=np.tile(np.arange(4), 4),
                               y=np.tile([4., 5., 5., 6.], 4), threshold=5.)
        real = np.arange(16)
        pseudo = real.copy().reshape(4, 4)
        pseudo[:, 1] = np.roll(pseudo[:, 1], 1)
        pseudo[:, 2] = np.roll(pseudo[:, 2], 2)
        g = wd.Groups(real, np.full(4, 4), pseudo.ravel())
        r = audit.breakdown(data, g)
        expected = Counter()
        for ids in pseudo:
            for a, b in combinations(ids, 2):
                key = "high_" if min(data.y[a], data.y[b]) >= 5 else "other_"
                expected["pairs"] += 1
                expected[key+"pairs"] += 1
                if data.event[a] == data.event[b]:
                    expected["survived"] += 1
                    expected[key+"survived"] += 1
        for key in ("pairs", "high_pairs", "survived", "high_survived"):
            self.assertEqual(expected[key], r[key])
        self.assertEqual(r["moved"], 8)
        mixed = wd.Groups(pseudo.ravel().copy(), np.full(4, 4), pseudo.ravel().copy())
        with self.assertRaises(ValueError):
            audit.breakdown(data, mixed)
        pseudo[1, 0] = pseudo[0, 0]
        with self.assertRaises(ValueError):
            audit.breakdown(data, g)

    def test_records_and_nested(self):
        events = np.repeat(np.arange(24), 10)
        high = np.tile([4.2, 4.2, 5., 5., 5., 5., 4.5, 5., 5., 6.], 24)
        seq = events
        role = SimpleNamespace(train=np.arange(120), panel=np.arange(120, 220), test=np.arange(220, 240),
                               weights=np.ones(100), calfold=1, testfold=0)
        data = SimpleNamespace(tag="stead", seq=seq, y=high, event=events,
                               fold=np.repeat([2, 1, 0], [120, 100, 20]), good=np.ones(240, bool),
                               roles=[role], threshold=5.)
        samples = {b: wd.sample(data, 0, b) for b in wd.BUDGETS}
        audit.validate_samples(data, 0, samples)
        from dataclasses import replace
        extra = samples["half"]
        duplicate = replace(extra, p=np.r_[extra.p, extra.p[:1]])
        with self.assertRaises(ArithmeticError):
            audit.validate_samples(data, 0, {**samples, "half": duplicate})
        samples["quarter"].e[0] = samples["quarter"].e[1]
        with self.assertRaises(ArithmeticError):
            audit.validate_samples(data, 0, samples)

    def test_output_is_immutable(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            audit.write_table(path, "tab", [dict(key=7)])
            audit.write_table(path, "tab", [dict(key=7)])
            with self.assertRaises(FileExistsError):
                audit.write_table(path, "tab", [dict(key=8)])


if __name__ == "__main__":
    unittest.main()
