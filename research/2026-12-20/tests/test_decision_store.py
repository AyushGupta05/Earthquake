import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments import decision_store as s


class ForecastStore(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = Path(t.name)
        self.meta = self.dir/"summary"
        self.rows = np.arange(7)

    def save(self, stage, key):
        v = {n:self.rows+.25 for n in s.names(stage)}
        ids = dict(task=key, stage=stage, archive=s.data.SOURCES[key][1])
        return s.record(stage, key, self.rows, v, ids, {}, self.dir, self.meta)

    def test_replay(self):
        a = self.save("time", "metro")
        args = self.dir, self.meta
        info = a["identity"]
        p = s.read("time", "metro", self.rows, info, *args)
        np.testing.assert_array_equal(p["P248"], self.rows+.25)
        with self.assertRaises(ValueError):
            self.save("time", "metro")
        for rows, identity in [(self.rows[::-1], info), (self.rows, {"task":"wrong"})]:
            with self.assertRaises(ValueError):
                s.read("time", "metro", rows, identity, *args)
        private, _ = s.locations("time", "metro", *args)
        private.write_bytes(private.read_bytes()+b"1")
        with self.assertRaises(ValueError):
            s.read("time", "metro", self.rows, info, *args)

    def test_complete_dependencies(self):
        args = self.dir, self.meta
        with self.assertRaises(FileNotFoundError):
            s.seal("shuffle", *args, create=True)
        for stage in s.data.STAGES:
            for task in s.data.SOURCES:
                self.save(stage, task)
            with self.assertRaises(FileNotFoundError):
                s.seal(stage, *args)
            s.seal(stage, *args, create=True)
            self.assertEqual(stage == "shuffle", "prior" in s.seal(stage, *args))
        _, f = s.locations("time", "news", *args)
        s.write(f, dict(**json.loads(f.read_text()), change=True))
        with self.assertRaises(ArithmeticError):
            s.seal("shuffle", *args)

    def test_invalid(self):
        v = {n:self.rows+.25 for n in s.names("earthquake")}
        v["raw_mse"] += .01
        with self.assertRaises(AssertionError):
            s.record("earthquake", "flag", self.rows, v, {}, {}, self.dir, self.meta)
        with self.assertRaises(ValueError):
            s.record("earthquake", "flag", self.rows*0, v, {}, {}, self.dir, self.meta)
