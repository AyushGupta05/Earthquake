"""Independent extrema and arithmetic tests. Generated records only."""
from fractions import Fraction
from itertools import product
from unittest import TestCase, mock

import numpy as np

from experiments import wave_inference
from experiments import wave_stress as w


def oracle(groups, gamma):
    """Enumerate the corners of the box of sequence weights."""
    answer = Fraction(0)
    for weights in product((4, 4+gamma), repeat=len(groups)):
        lx = sum(m*l for m, (l, h) in zip(weights, groups, strict=True))
        hx = sum(m*h for m, (l, h) in zip(weights, groups, strict=True))
        if hx >= 0:
            return None
        answer = max(answer, Fraction(lx, -hx))
    return answer


def contrast(y, a, b, sequence, t):
    g = w.sums._groups(y, t, np.zeros_like(sequence), sequence)
    bits, powers = w.sums._layout(g, y, dict(a=a, b=b))
    targets = list(w.sums._digits(y, g.order, powers))
    result = w.compare(g, t, y, 1 << -powers[-1], a, b,
                       *(w.losses(x, y, g, bits, powers, targets) for x in (a, b)))
    return result


def exact(x):
    return Fraction(float(x))


class StressTests(TestCase):
    def test_algebra_ties_and_strict_tail(self):
        for mixed in [[(0, -2)], [(0, 0)], [(1, 0)], [(1, 2), (2, -8), (-1, 3)],
                      [(1, -1), (2, -2), (-1, 1)], [(0, -5), (0, 4)], [(2, -8), (-7, 1)],
                      [(4, -1), (-1, 1), (6, -3)], [(12, -30), (0, 1), (-2, 5), (1, -1)]]:
            for gamma in (0, 1):
                for rest in [[], [(2, 0), (-9, 0)], [(5, 0), (3, 0), (-3, 0)]]:
                    fixed = sum(w._line(l, gamma) for l, _ in rest)
                    self.assertEqual(w.minimum(fixed, mixed, gamma), oracle(mixed+rest, gamma))

    def test_exact_rational_sweep_vs_exhaustive_corners(self):
        rng = np.random.default_rng(3254)
        for _ in range(150):
            mixed = [tuple(map(int, x)) for x in rng.integers(-25, 26, (5, 2))]
            mixed.append((20, -45))
            for gamma in (0, 1):
                self.assertEqual(w.minimum(0, mixed, gamma), oracle(mixed, gamma))

    def test_only_overall_may_tie(self):
        y = np.array([0., 2.])
        a, b = np.array([1., 2.]), np.array([0., 1.])
        seq = np.array([1, 2])
        z = contrast(y, a, b, seq, 2)
        self.assertEqual(z["original_odds_floor"], 1.)
        self.assertEqual(z["original_both"], 1)
        self.assertEqual(z["stress_odds_floor"], 1.25)
        self.assertEqual(z["stress_both"], 0)
        self.assertEqual(contrast(y, a, b, seq*0, 2)["stress_odds_floor"], 1.)
        tie = contrast(y, b, b, seq, 2)
        self.assertEqual(tie["stress_odds_floor"], "")
        self.assertEqual(tie["original_both"], 0)
        self.assertEqual(tie["original_overall_ok"], 1)

    def test_integer_totals_crossings_and_bias(self):
        y = np.array([1., 2., 4., 2., 1., 3., 2., 0., 1.])
        a = np.array([1.+2**-51, 3., 4., 1., 2., 9., 2., 2., 0.])
        b = np.array([2., 2., 2., 2., 2., -1., 1., 2., 0.])
        s = np.array([5, 1, 5, 1, 1, 1, 3, 5, 6])
        x = contrast(y, a, b, s, 2.)
        groups = {}
        move = over = 0
        for yy, aa, bb, ss in zip(y, a, b, s, strict=True):
            l, p, q = map(exact, (yy, aa, bb))
            groups.setdefault(ss, [0, 0])[int(l >= 2)] += abs(p-l)-abs(q-l)
            if l >= 2:
                move += p-q
                over += max(0, p-l)-max(0, q-l)
        self.assertEqual(x["high_overshoot_change"], float(over/5))
        self.assertEqual(x["high_movement"], float(move/5))
        self.assertEqual(x["delta_tail"], float((2*over-move)/5))
        self.assertEqual([x[k] for k in ("repaired_misses", "new_misses", "repaired_false", "new_false")],
                         [2, 1, 1, 0])
        for gamma, name in [(0, "original"), (1, "stress")]:
            root = oracle(list(groups.values()), gamma)
            self.assertEqual(x[name+"_odds_floor"], "" if root is None else float(root))

    def test_unrepresentable_positive_quantity_is_not_zero(self):
        with self.assertRaises(ArithmeticError):
            w._rounded(Fraction(1, 1 << 1076))

    def test_full_comparison_lists_and_denominators(self):
        for route in ("A", "B"):
            rng = np.random.default_rng(812)
            y = rng.normal(5., .3, 50)
            fold = np.arange(50)//10
            seq = np.arange(50)//2
            raw = y, 5, fold, np.arange(50), seq, y>0
            tag = "stead"
            sec = 3
            main = w.public.MAIN[route]
            names = [main, *w.references(route)]
            self.assertEqual(len(names), 13 if route == "A" else 12)
            panel = {k: y+rng.normal(0., .12, len(y)) for k in names}
            r = wave_inference.evaluate(*raw, panel, [(main, k) for k in names[1:]], seed=4, draws=19)
            tables = {"pairs": {(tag, sec, x["method"], x["reference"]): x for x in r["pairs"]},
                      "scores": {(tag, sec, x["method"]): x for x in r["scores"]},
                      "support": {(tag, sec): r["support"][0]}}
            z = list(w.analyze(route, tag, sec, raw, panel, tables))
            self.assertEqual([a["reference"] for a in z], names[1:])
            tables["scores"][tag, sec, main]["miss"] += 1
            with self.assertRaisesRegex(ArithmeticError, "Threshold"):
                list(w.analyze(route, tag, sec, raw, panel, tables))

    def test_refuse_missing_release_or_empty_tail(self):
        with mock.patch.object(w.public, "verify", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                w.run("B", seal_a="1"*64, aggregate_a="2"*64)
        y = np.array([1., 2.])
        with self.assertRaises(ValueError):
            contrast(y, y, y, np.array([1, 2]), 5.)
