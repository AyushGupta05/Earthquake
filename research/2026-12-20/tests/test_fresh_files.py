from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import io
import json
import unittest

import numpy as np

from experiments.fresh_files import constants,inventory,names,STATS
from experiments.fresh_station import FreshStation
from experiments.replay import THRESHOLDS


def prepared(base):
    study = base/"tailrisk"
    study.mkdir()
    for f in ("common.py","models.py"):
        (study/f).touch()
    source = {}
    for name,v in STATS.items():
        f = io.BytesIO()
        np.save(f,np.asarray(v,"<f8"),allow_pickle=False)
        b = f.getvalue()
        source[name] = {"size":len(b),"sha256":hashlib.sha256(b).hexdigest()}
    return study,source


class InputCheck(unittest.TestCase):
    def test_recreate_and_validate_only(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            study,pins = prepared(root)
            constants(study,pins)
            constants(study,pins)
            for name in STATS:
                np.testing.assert_array_equal(np.load(root/name),STATS[name])
            p = root/"train_mean_full.npy"
            p.write_bytes(b"unrelated")
            with self.assertRaises(FileExistsError):
                constants(study,pins)
            self.assertEqual(p.read_bytes(),b"unrelated")

    def test_check_both_before_writing(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            study,pins = prepared(root)
            pins["train_mean_full.npy"]["size"] += 1
            with self.assertRaises(ValueError):
                constants(study,pins)
            self.assertFalse(list(root.glob("*.npy")))

    def test_inventory_is_restricted_and_detects_changes(self):
        files = [f for t in THRESHOLDS for f in names(t)]
        self.assertEqual(len(set(files)),38)
        self.assertFalse(any("trigger" in f or "actions" in f or "panel" in f for f in files))
        with self.assertRaises(ValueError):
            names("../chile")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"chile").mkdir()
            for f in names("chile"):
                (root/f).write_bytes(b"v1")
            (root/"chile"/"training.npy").touch()
            first = inventory(root,["chile"])
            self.assertEqual(set(first),set(names("chile")))
            self.assertEqual(first,inventory(root,["chile"],first))
            (root/"chile"/"motion.npz").write_bytes(b"v2")
            with self.assertRaises(ValueError):
                inventory(root,["chile"],first)

    def test_reject_other_rule_before_reading_weights(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            cfg = dict(catalogue="stead",scale="full",fold=3,version=1,c=.29,rule="other")
            (path/"station.json").write_text(json.dumps(cfg))
            (path/"compact.json.gz").write_bytes(b"incorrect")
            with self.assertRaises(ValueError):
                FreshStation(path,path,"stead","full",2)
            with self.assertRaises(ValueError):
                FreshStation(path,path,"stead","full",3)

    def test_sensor_is_explicit(self):
        with self.assertRaises(ValueError):
            FreshStation.forecast(object(),None,None,None,1,"False")
