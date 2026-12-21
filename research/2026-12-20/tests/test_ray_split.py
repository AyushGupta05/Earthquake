import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.ray_audit import run
from experiments.ray_split import membership, pack, run_steps


def rows(n=240):
    ids = np.arange(n)
    y = 5.5+np.sin(ids)
    r = np.full((n, 3), 3.9)
    ctx = dict(y=y, high=y >= 5., keep=np.ones(n, bool), fold=ids//n, n=np.ones(n, int),
               station=ids % 10, all_events=n, ev=ids, pair=ids, seq=ids)
    return ctx, r, r+1., ids % 2


class TestRaySplit(unittest.TestCase):
    def test_group_encoding(self):
        k = np.array([0, 5, 13, 5, 0])
        with patch("experiments.ray_split.os.urandom", return_value=bytes([80])):
            entry = pack(k)
        np.testing.assert_array_equal(membership(k, entry), [0, 1, 0, 1, 0])
        with self.assertRaises(ValueError):
            membership(k[::-1]+1, entry)

    def test_held_labels_do_not_choose_their_own_step(self):
        ctx, r, v, bits = rows()
        hold = bits == 1
        out, logs = run_steps(ctx, r, v, 5., bits, .05/150)
        np.testing.assert_allclose(out["P114"], 4.15)
        self.assertTrue((out["locked"] < 3.95).all())
        ctx["y"][hold] = 2.
        newer, audit = run_steps(ctx, r, v, 5., bits, .05/150)
        for key in out:
            np.testing.assert_array_equal(newer[key][hold], out[key][hold])
        np.testing.assert_array_equal(newer["P114"][~hold], r[~hold])
        self.assertFalse(any(a["unsafe"] for a in logs))
        self.assertEqual(sum(a["unsafe"] for a in audit if a["method"] == "P114"), 3)

    def test_empty_sides_and_singletons(self):
        ctx, r, v, bits = rows(4)
        ctx["fold"] = bits
        out, _ = run_steps(ctx, r, v, 5., bits, .05/150)
        for key in ("empirical", "P114", "common", "bet", "nominal"):
            np.testing.assert_array_equal(out[key], r)
        ctx["seq"][:] = 0
        with self.assertRaises(ValueError):
            run_steps(ctx, r, v, 5., bits, .05/150)

    def test_end_to_end(self):
        ctx, r, v, bits = rows(90)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root/"split.json"
            with patch("experiments.ray_split.os.urandom", return_value=np.packbits(bits).tobytes()):
                split.write_text(json.dumps({"stead": pack(ctx["seq"])}))
            with patch("experiments.ray_audit.endpoints", return_value=(ctx, r, v)), patch("builtins.print"):
                run(root, "stead", "pilot", 5, root, split)
            x = pd.read_csv(root/"5/pilot/stead_ledger.csv")
            self.assertEqual(len(x), 36)
            self.assertEqual(x.query("method == 'unchanged'").point_pass.sum(), 0)
            self.assertEqual(x.query("method == 'P114'").point_pass.sum(), 3)
            self.assertEqual(set(x.query("method == 'P114'").models), {5})
