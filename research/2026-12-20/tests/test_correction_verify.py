"""Checks independent of the archived outcomes and forecasts."""
from fractions import Fraction as Q
import unittest

import numpy as np

from experiments import correction_ceiling as ceiling
from experiments import correction_verify as verify


def panel():
    y = np.array([1., 0., 0., 1., -1., 0.])
    b = np.zeros(6)
    a = np.array([1., -1., -1., 1., -1., 1.])
    group = np.array([3, 3, 1, 2, 2, 4])
    forecasts = {k: b.copy() for k in verify.REFS}
    forecasts["P274"] = a
    return y, group, 1., forecasts


def strings(d):
    return {k: str(v) for k, v in d.items()}


class Verification(unittest.TestCase):
    def test_direct_numbers(self):
        y, group, cut, points = panel()
        replay = verify.Replay(y, group, cut, points)
        self.assertEqual(replay.limits, (3, 2))
        self.assertEqual(replay.high, [0, 1, 1, 0])
        self.assertEqual(replay.medians(True), (1, 0))
        self.assertEqual(replay.medians(False), (0,))
        self.assertEqual(replay.medians(True, True), (1, 0))
        self.assertEqual(replay.rounded((Q(1), Q(0))), (2, 0))
        self.assertEqual(replay.direct((Q(1), Q(0)), Q(0)).sums, (2, 0))

    def test_deletion_and_confusion(self):
        replay = verify.Replay(*panel())
        out = replay.direct((Q(1), Q(0)))
        self.assertEqual((out.missed, out.false), (0, 1))
        cert = replay.deletions(out)
        self.assertEqual(cert["deletions"], 4)
        self.assertEqual(cert["material_left"], 4)
        self.assertEqual(cert["worst_all"], 0.)
        self.assertEqual(cert["worst_tail"], -1.)
        y, group, cut, points = panel()
        group[0] = 2
        replay = verify.Replay(y, group, cut, points)
        empty = replay.deletions(replay.direct((Q(1), Q(0))))
        self.assertEqual(empty["missing_high"], 1)
        self.assertEqual(empty["overall_harms"], 1)
        self.assertAlmostEqual(empty["worst_all"], 1 / 3)

    def test_denominator_and_kink(self):
        y, g, t, p = panel()
        p["P274"][0] = 3.
        r = verify.Replay(y, g, t, p)
        self.assertEqual(r.medians(True), (Q(1, 3), 0))
        self.assertEqual(r.direct((Q(1, 3), Q(0)), Q(0)).sums[1], Q(2, 3))
        with self.assertRaises(ArithmeticError):
            r.direct((Q(1, 2), Q(0)), Q(0))
        with self.assertRaises(ValueError):
            r.direct((Q(1, 2), Q(0)), Q(-1))
        with self.assertRaises(ValueError):
            r.direct((Q(2),))
        with self.assertRaises(ArithmeticError):
            verify.integer(0.1, 1)

    def test_joint_references_and_inverse(self):
        y, g, t, p = panel()
        p["mix"] = np.array([0., 0., 0., 0., -1., 0.])
        p["pool"] = np.array([1., 2., 3., 0., -1., 1.])
        replay = verify.Replay(y, g, t, p)
        self.assertEqual(replay.limits, (2, 1))
        both = ceiling.case("example", 1, y, g, t, p)
        for row, cert in both:
            if row["family"] == "common":
                self.assertFalse(row["original"])
                self.assertEqual(cert["best_feasible"], False)
            else:
                self.assertTrue(row["material"])
                result = verify.verify(replay, strings(cert), row)
                for key in ("catExpandedMAE_mae", "pool_delta", "mix_high", "mix_delta_high"):
                    with self.assertRaisesRegex(ArithmeticError, "reference"):
                        verify.verify(replay, strings(cert), dict(row, **{key: -10.}))
                self.assertTrue(result["exact_material"])
                self.assertTrue(result["inside_material"])  # Both objectives minimize at (1, 0).

    def test_infeasible_tail_and_bad_certificates(self):
        y, group, cut, points = panel()
        points["P274"][:] = 0.
        replay = verify.Replay(y, group, cut, points)
        for row, cert in ceiling.case("toy", 3, y, group, cut, points):
            self.assertFalse(cert["price_feasible"])
            self.assertIsNone(row["extra_mae"])
            self.assertFalse(verify.verify(replay, strings(cert), row)["exact_original"])
            for name in ["best_high", "best_overall", "cap", "tail_ref"]:
                bad = dict(strings(cert), **{name: "999"})
                with self.assertRaises(ArithmeticError):
                    verify.verify(replay, bad, row)
        with self.assertRaises(ValueError):
            verify.read_action({"a_plus": "1/2", "a_minus": "2/5"}, "a", False)

    def test_individual_omissions(self):
        rng = np.random.default_rng(5)
        for _ in range(10):
            y = rng.integers(-4, 7, 14) / 4
            g = np.arange(14) // 2
            f = {k: rng.integers(-5, 7, 14) / 4 for k in (*verify.REFS, "P274")}
            rep = verify.Replay(y, g, .5, f)
            s = (Q(1, 4), Q(1, 2))
            diag = rep.deletions(rep.direct(s))
            issued = ceiling.issued(f[verify.REFS[0]], f["P274"], *s)
            overall = stricter = invalid = bad = 0
            for ix in np.unique(g):
                keep = g != ix
                rare = keep & (y >= .5)
                def diffs(mask):
                    return (np.abs(issued - y)[mask].sum(),
                            min(np.abs(f[k] - y)[mask].sum() for k in verify.REFS))
                a, b = diffs(keep)
                bad += int(a > b)
                if not rare.any():
                    invalid += 1
                    continue
                h, j = diffs(rare)
                overall += int(a <= b and h < j)
                stricter += int(a <= b and h < j and 20 * h <= 19 * j)
            self.assertEqual((diag["original_left"], diag["material_left"],
                              diag["missing_high"], diag["overall_harms"]),
                             (overall, stricter, invalid, bad))
