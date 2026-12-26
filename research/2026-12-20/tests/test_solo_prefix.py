from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments import solo_prefix as sp


class SoloPrefix(unittest.TestCase):
    def test_store_and_resume(self):
        ids = np.array([0, 3, 4])
        config = dict(protocol=275, heads=list(sp.HEADS), chunk=sp.CHUNK)
        sample = dict(mass=np.full((3, len(sp.HEADS), 101), 1./101, dtype="f4"),
                      sta=np.zeros((3, 4)), spec=np.ones((3, 32)))
        role = SimpleNamespace(testfold=4, output=lambda:ids)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            run = sp.pin(folder, config)
            item = sp.identity(run, ids, 4, 3, 0)
            with patch.object(sp, "segment", return_value=(sample, 0.)) as fun:
                log = sp.produce(None, None, ids, folder, item)
                self.assertEqual(sp.produce(None, None, ids, folder, item), log)
                fun.assert_called_once()
            [(a, b, heads, sta, spec)] = list(sp.retrieve(folder, role, 3))
            self.assertEqual((a, b), (0, 3))
            self.assertEqual(tuple(heads), sp.HEADS)
            np.testing.assert_array_equal(sta, sample["sta"])
            np.testing.assert_array_equal(spec, sample["spec"])
            with self.assertRaises(ValueError):
                sp.produce(None, None, ids, folder, sp.identity(run, ids[::-1], 4, 3, 0))
            sp.names(folder, 4, 3, 0)[0].write_bytes(b"bad")
            with self.assertRaises(ValueError):
                list(sp.retrieve(folder, role, 3))

    def test_trace_check(self):
        sender = SimpleNamespace(t=6., predict=lambda *args:{"mix":np.array([1.])})
        model = SimpleNamespace(rules={5:sender}, forecast=lambda *args:{"mix":1.})
        banks = np.full((len(sp.HEADS), 101), 1./101)
        args = model, (None, None, None, 5), banks, np.ones(32), np.zeros(4)
        self.assertEqual(sp.verify(*args), 0.)
        model.forecast = lambda *args:{"mix":1.01}
        with self.assertRaises(ArithmeticError):
            sp.verify(*args)
        self.assertEqual(list(sp.parts(2050)), [(0, 2048), (2048, 2050)])


if __name__ == "__main__":
    unittest.main()
