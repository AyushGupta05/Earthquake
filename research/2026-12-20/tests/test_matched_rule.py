import unittest
from unittest.mock import patch

import numpy as np

from experiments.matched_audit import cross
from experiments.matched_replay import SOURCES, check_existing
from experiments.matched_rule import LAYOUTS, Rule, combine, configurations, fit, inputs, with_deadlines
from experiments.replay import median
from experiments.triplet import aggregate, layout


class Match(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6)
        self.bank = {key: rng.random((9, 3, 101), dtype="f4") for key in "ABCDEFG"}

    def test_network_roles(self):
        self.assertEqual(tuple(SOURCES[k] for k in "ADE"), layout("012"))
        self.assertEqual(tuple(SOURCES[k] for k in "ABC"), layout("free"))
        self.assertEqual(configurations("archive"), ("ABE", "ADC", "ABCDE"))
        self.assertEqual(configurations("pilot"), configurations("archive")+("ABCFG",))
        self.assertEqual(configurations("full"), configurations("pilot"))
        for name in configurations("full"):
            x = {k: self.bank[k][:, 0] for k in name}
            p, r, e = inputs(name, x)
            source = "A" if len(name) == 3 else "ABC"
            end = "D" if name == "ADC" else name[-1]
            self.assertEqual(LAYOUTS[name], (source, end))
            np.testing.assert_array_equal(r, median(np.mean([x[k] for k in source], axis=0)))
            np.testing.assert_array_equal(p, (sum(x[k].astype(float) for k in name)/len(x)).astype("f4"))
            np.testing.assert_array_equal(e, median(x[end]))
        with self.assertRaises(ValueError):
            combine(x, "AA")
        with self.assertRaises(ValueError):
            inputs("ABC", {k: x[k] for k in "ABC"})
        with self.assertRaises(ValueError):
            inputs("ABE", {k: self.bank[k][:, 0] for k in "ABEF"})

    def test_primary_equalities(self):
        x = self.bank
        raw = np.stack([x[k] for k in "ADE"], axis=2)
        pooled = np.stack([aggregate(raw[:, j])[0] for j in range(3)], axis=1)
        dual = np.stack([median(x["A"]), median(x["E"])], axis=-1)
        mean = median(np.stack([x[k] for k in "ABC"], axis=2).mean(axis=2))
        check_existing(x, mean, dual, pooled)
        x["D"][0, 1, 29] *= .1
        with self.assertRaises(AssertionError):
            check_existing(x, mean, dual, pooled)

    def test_wiring_of_reduced_decisions(self):
        for name in LAYOUTS:
            cov = np.ones((9, 3, 1))
            labels = np.full(9, 7.)
            rows = np.arange(9)
            subset = {k: self.bank[k] for k in name}
            with patch("experiments.matched_rule.fit_epoch",
                       return_value=({}, np.ones(9))) as trainer:
                obj = fit("geofon", 4, name, subset, labels, np.ones(9), rows, rows,
                          rows, cov[:, 0], cov, cov)
                self.assertEqual(trainer.call_count, 3)
                self.assertEqual(obj["g"], 1.)
            with patch("experiments.matched_rule.Epoch") as cls:
                cls.return_value.estimate.return_value = {"P58": np.ones(9)}
                r = Rule(obj, "geofon", 4, name)
                z = {k: a[:, 1] for k, a in subset.items()}
                out = r.predict(z, 3, cov[:, 0], cov[:, 1], cov[:, 1], rows)
                np.testing.assert_array_equal(out[name], np.ones(9))
                if len(name) == 5:
                    np.testing.assert_allclose(out[name+"_mean"], sum(median(u).astype(float)
                                                                          for u in z.values())/5.)
            with self.assertRaises(ValueError):
                Rule(obj, "geofon", 3, name)

    def test_deadline_and_ties(self):
        pts = {key: np.ones((4, 3)) for key in ("ABE", "ADC")}
        pts.update({key+"_pool": np.zeros((4, 3)) for key in ("ABE", "ADC")})
        result = with_deadlines(pts)
        np.testing.assert_allclose(result["ADC_time"][0], [np.sqrt(.2), np.sqrt(.6), 1.])
        ctx = dict(y=np.array([0., 0., 5., 5.]), high=np.array([False, False, True, True]))
        table = list(cross("stead", "archive", ctx, pts))
        self.assertEqual(len(table), 4*3*3)
        for row in table:
            self.assertEqual(row["d_MAE"], 0.)
            self.assertEqual(row["point_pass"], row["d_tail"] < 0.)
        self.assertEqual(sum(row["point_pass"] for row in table), 12)
