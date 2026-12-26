from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import decision_scale as scale, decision_scale_eval as scoring
from experiments.fresh_split import Assignment


class ScaleChecks(unittest.TestCase):
    def test_arithmetic_includes_hidden_sign_change(self):
        frame = pd.DataFrame([dict(task="chile", seconds=1, method="P248", reference="pool",
                                   delta=-1.e-17, delta_high=1.e-17)])
        checks = {("P248", "pool"):dict(delta=1.e-17, delta_high=0.)}
        row, = scoring.arithmetic("chile", 1, frame, checks)
        self.assertTrue(row["delta_changed"])
        self.assertTrue(row["delta_high_changed"])

    def test_posterior_ledger(self):
        record = scale.dv.read(scale.LEDGER)["pilot_geofon_0"]
        records = [dict(head=h, seed=int(s), sha256=d, outputs=v["outputs"], ensemble=h, fold=0)
                   for h, v in record.items() for s, d in v["seeds"].items()]
        self.assertEqual(scale.posterior("geofon", 0, "pilot", records),
                         {h:v["outputs"] for h, v in record.items()})
        for rows in (records[:-1], records+records[:1], [dict(r, outputs="other") for r in records],
                     [dict(r, sha256="other") for r in records], [dict(r, fold=1) for r in records]):
            with self.assertRaises(ValueError):
                scale.posterior("geofon", 0, "pilot", rows)

    def test_cross_scale_source(self):
        y = np.arange(6, dtype=float)
        sample = scoring.Sample(y, 3., np.arange(6))
        out = {k:y-.1 for k in scale.methods("chile")}
        out["P248"] = y.copy()
        pairs = pd.DataFrame(scoring.evaluate("chile", 1, sample, out)["pairs"])
        scoring.check_contrasts("chile", 1, sample, out, pairs)
        for key, value in (("delta", -.2), ("delta_high", -.2), ("paired", False), ("survives", False)):
            altered = pairs.copy()
            altered.loc[altered.method == "P248", key] = value
            with self.assertRaises(ArithmeticError):
                scoring.check_contrasts("chile", 1, sample, out, altered)

    def test_held_out_records(self):
        k = Assignment(0, 1, np.array([3, 4]), np.array([1, 2]), np.ones(2),
                       np.array([0]), 2, 2)
        f = np.array([0, 1, 1, 2, 3])
        event = np.arange(5)
        group = np.array([0, 1, 1, 2, 2])
        scale.validate_roles(k, f, event, group)
        for a, b in ((0, 1), (0, 3), (1, 4)):
            wrong = event.copy()
            wrong[b] = wrong[a]
            with self.assertRaises(ValueError):
                scale.validate_roles(k, f, wrong, group)
        with self.assertRaises(AssertionError):
            scale.validate_roles(k, f*0, event, group)

    def test_comparators(self):
        names = set(scale.methods("geofon"))
        self.assertEqual(names - {"free15"}, set(scale.methods("chile")))
        self.assertTrue(set(scale.ctl.POINTS).issubset(names))
        with self.assertRaises(ValueError):
            scale.methods("stead")
        y = np.array([1., 3., 4., 6., 7., 8.])
        g = np.array([1, 2, 2, 3, 4, 4])
        sample = scoring.Sample(y, 6., g, np.arange(len(y)))
        out = {k:y-1 for k in scale.methods("chile")}
        out["P248"] = y.copy()
        row = scoring.evaluate("chile", 1, sample, out)
        self.assertEqual(row["support"][0]["high"], 3)
        for pair in row["pairs"]:
            self.assertEqual(pair["paired"], pair["method"] == "P248")
        with self.assertRaises(ValueError):
            scoring.evaluate("chile", 1, sample, {**out, "free15":y})

    def test_changing_signs(self):
        methods = [k for k in scale.methods("chile") if k != "eqdgr"]
        pairs = scoring.ev.pairs(methods)
        rows = pd.DataFrame([dict(task="chile", seconds=s, method=k, reference=r,
                                  delta=0., delta_high=-.1, paired=True, survives=True)
                             for s in (1, 3, 5) for k, r in pairs])
        altered = rows.copy()
        select = ((rows.method == "P248") & (rows.reference == "pool") & (rows.seconds == 1))
        altered.loc[select, "delta"] = 1.e-17
        altered.loc[select, ["paired", "survives"]] = False
        signs, joint = scoring.contrast(rows, altered, "chile")
        self.assertEqual(signs.delta_sign_change.sum(), 1)
        self.assertEqual(signs.decision_change.sum(), 1)
        self.assertEqual(joint.all_three.sum(), 5)
        self.assertEqual(joint.all_three_pilot.sum(), 6)
        self.assertEqual(joint.added.sum(), 6)
        with self.assertRaises(ValueError):
            scoring.contrast(rows.iloc[1:], altered, "chile")
        altered.loc[select, "paired"] = True
        with self.assertRaises(ArithmeticError):
            scoring.contrast(rows, altered, "chile")

    def test_pilot_rejects_stale_roles(self):
        errors = {k:0. for k in scale.methods("geofon") if k not in ("eqdgr", "free15")}
        meta = dict(identity={"test":"stale"}, key="geofon_f0_s1", seed=274000, errors=errors)
        with self.assertRaises(ValueError):
            scale.check_pilot_log(meta, {"test":"current"})

    def test_pins(self):
        with TemporaryDirectory() as name:
            d = Path(name)
            path, meta = d/"forecasts"/"scale"/"key.npz", d/"scale"/"key.json"
            ids = np.array([4, 7], dtype=int)
            forecasts = {k:np.arange(2, dtype=float) for k in scale.methods("chile")}
            uid = dict(task="chile", stage=scale.STAGE, fold=0, seconds=1)
            proof = scale.dv.read(scale.PROOF)
            info = {k:proof[k] for k in ("seed", "selection", "risk", "features", "held")}
            with patch.object(scale.store, "locations", return_value=(path, meta)), \
                    patch.object(scale.dv, "PUBLIC", d), \
                    patch.object(scale.dv, "PRIVATE", d):
                scale.save("key", uid, ids, forecasts, info)
                with self.assertRaises(ValueError):
                    scale.save("key", uid, ids, forecasts, info)
                with self.assertRaises(ValueError):
                    scale.read("key", {**uid, "task":"geofon"}, ids)
                self.assertEqual(set(scale.read("key", uid, ids)), set(forecasts))
                with self.assertRaises(ArithmeticError):
                    scale.read("key", uid, ids[::-1])
                self.assertEqual(scale.dv.read(meta)["rows"], scale.digest_array(ids))
                self.assertEqual(scale.dv.read(meta)["sha256"], scale.file_id(path))
                for damage in [dict(seed=274001), dict(held="wrong"), dict(risk=[])]:
                    with self.assertRaises(ValueError):
                        scale.check_plans({**info, **damage}, uid)
                info["selection"][1]["price_share"] += .01
                with self.assertRaises(ValueError):
                    scale.check_plans(info, uid)
                data = scale.dv.read(meta)
                data["features"] = "a"*64
                scale.store.write(meta, data)
                with self.assertRaises(ValueError):
                    scale.read("key", uid, ids)
