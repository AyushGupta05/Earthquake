import copy
from fractions import Fraction
import unittest

import numpy as np

from experiments import wave_inference as wi, wave_verify as wv


class IndependentTotals(unittest.TestCase):
    def test_exact_sums_include_subnormal_signed_and_nearly_equal_values(self):
        rng = np.random.default_rng(142)
        a = np.r_[np.ldexp(rng.uniform(-1., 1., 2048), rng.integers(-1020, 1024, 2048)),
                  1.e16, np.nextafter(0., 1.), np.finfo(float).max, -0., -np.finfo(float).max]
        b = np.roll(a, 1)
        oracle = sum(abs(Fraction(float(p))-Fraction(float(q))) for p, q in zip(a, b))
        self.assertEqual(Fraction(wv._loss(a, b), wv._UNIT), oracle)
        self.assertEqual(wv._loss(a, a), 0)
        self.assertEqual(wv._loss(a, b), wv._loss(b, a))

    def test_chunk_break(self):
        n = (1 << 20) + 5
        a = np.full(n, np.nextafter(1., 0.))
        b = np.full(n, 2.)
        expected = (Fraction(2)-Fraction(float(a[0])))*n
        self.assertEqual(Fraction(wv._loss(a, b), wv._UNIT), expected)

    def make(self, threshold=5.):
        y = np.array([5., 3., 6., 4., 7., 8., 0., 1., 2., 9.])
        fold = np.array([0, 0, 0, 0, 1, 2, 2, 3, 3, 4])
        forecasts = {"b": y+20., "a": y+19., "d": y-2., "e": y-2.}
        pairs = [("a", "b"), ("d", "e")]
        ix = np.arange(len(y))
        table = wi.evaluate(y, threshold, fold, ix, ix, y > 2., forecasts, pairs, seed=28310)
        return y, fold, forecasts, table

    def test_independent_verification_and_no_high(self):
        for t in (0., 5., 12.):
            y, fold, forecasts, report = self.make(t)
            check = wv.verify(y, t, fold, forecasts, report, expected_pairs=[("a", "b"), ("d", "e")])
            self.assertEqual((check["methods"], check["comparisons"], check["changed_signs"]),
                             (4, 2, 0))
            self.assertEqual(check["high"], (y >= t).sum())

    def test_joint_signal_and_exact_scarcity_thresholds(self):
        # In binary64, .06-.04 is just below .02. The exact gain change is 1/50.
        y = np.zeros(10)
        ix = np.arange(len(y))
        forecasts = {str(j): y+j for j in (47, 48, 49, 50)}
        pairs = [(str(j), "50") for j in (47, 48, 49)]
        shifts = [("47", "50", "48", "50")]
        result = wi.evaluate(y, 0., ix % 5, ix, ix, y == 0., forecasts, pairs,
                             seed=28310, scarcity=shifts)
        shift, = result["scarcity"]
        self.assertEqual(shift["gain_shift"], .02)
        self.assertEqual((shift["growth_2pt"], shift["nondecreasing"]), (1, 1))
        self.assertEqual(result["pairs"][2]["protected_2pct"], 1)
        wv.verify(y, 0., ix % 5, forecasts, result, expected_pairs=pairs, expected_scarcity=shifts)
        with self.assertRaises(ValueError):
            wv.verify(y, 0., ix % 5, forecasts, result, expected_scarcity=[])
        shift["growth_2pt"] = 0
        with self.assertRaises(ArithmeticError):
            wv.verify(y, 0., ix % 5, forecasts, result)

    def test_tiny_reversal_or_erased_scarcity_contrast(self):
        y = np.ones(4)
        ix = np.arange(len(y))
        pairs = [("thin", "reference"), ("full", "reference")]
        shifts = [pairs[0]+pairs[1]]
        for offset in (0., 1.e-16, -1.e-16):
            forecasts = {"thin": np.full_like(y, offset), "full": 0.*y, "reference": y+2.}
            result = wi.evaluate(y, 1., ix, ix, ix, y >= 0., forecasts, pairs,
                                 seed=28310, scarcity=shifts)
            wv.verify(y, 1., ix, forecasts, result)
            for key in ("gain_shift", "abs_gain_shift", "log_gain_shift", "overall_shift"):
                shift, = result["scarcity"]
                self.assertEqual(shift[key+"_lo"], shift[key])
                self.assertEqual(shift[key+"_hi"], shift[key])
                expected = -offset if key == "overall_shift" else offset
                self.assertEqual(np.sign(shift[key]), np.sign(expected))
                for changed in ([0., -expected] if offset else [-1.e-15]):
                    altered = copy.deepcopy(result)
                    altered["scarcity"][0][key] = changed
                    with self.assertRaises(ArithmeticError):
                        wv.verify(y, 1., ix, forecasts, altered)

    def test_malformed_or_changed_evidence(self):
        y, fold, forecasts, report = self.make()
        for section, i, name, value in (("support", 0, "n", 11), ("scores", 0, "overall", 13.),
                                       ("scores", 0, "miss", 7), ("scores", 0, "tail", np.nan),
                                       ("pairs", 0, "passed", 0), ("pairs", 0, "material", 0),
                                       ("pairs", 1, "delta", 1.e-30),
                                       ("pairs", 0, "delta_tail", -1.1)):
            wrong = copy.deepcopy(report)
            wrong[section][i][name] = value
            with self.assertRaises(ArithmeticError):
                wv.verify(y, 5., fold, forecasts, wrong)
        with self.assertRaises(ValueError):
            wv.verify(y, 5., fold[:-1], forecasts, report)
        with self.assertRaises(ValueError):
            wv.verify(y, 5., fold, {**forecasts, "d": y*np.nan}, report)
        with self.assertRaises(ValueError):
            wv.verify(y, 5., fold, {**forecasts, "z": y}, report)
        with self.assertRaises(ValueError):
            wv.verify(y, 5., fold, forecasts, report, expected_pairs=[("a", "b")])

    def test_sign_of_sub_ulp_change(self):
        y = np.full(20, 1.e16)
        p = {"a": np.ones_like(y), "b": np.zeros_like(y)}
        ix = np.arange(len(y))
        out = wi.evaluate(y, 1., ix % 5, ix, ix, y > 0., p, [("a", "b")], seed=28310)
        self.assertEqual(out["scores"][0]["overall"], out["scores"][1]["overall"])
        self.assertEqual(out["pairs"][0]["delta"], -1.)
        wv.verify(y, 1., ix % 5, p, out)
        out["pairs"][0]["delta"] = 0.
        with self.assertRaises(ArithmeticError):
            wv.verify(y, 1., ix % 5, p, out)


if __name__ == "__main__":
    unittest.main()
