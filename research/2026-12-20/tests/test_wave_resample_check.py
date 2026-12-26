"""Synthetic comparisons and direct rational oracles. No archive access."""
from fractions import Fraction
from unittest import TestCase, mock

import numpy as np

from experiments import wave_inference as primary
from experiments import wave_resample_check as check


def case(y, fold, seq, p, pairs, shifts=(), t=5., seed=28310, draws=53):
    """Make the same field maps as reading released CSV rows."""
    r = primary.evaluate(y, t, fold, np.arange(len(y)), seq, y > 0, p, pairs,
                         seed=seed, draws=draws, scarcity=shifts)

    def strings(row):
        return {k: str(v) for k, v in row.items()}

    return dict(y=y, threshold=t, fold=fold, sequence=seq, predictions=p,
                support=strings(r["support"][0]), seed=seed, draws=draws,
                pairs=dict(zip(pairs, map(strings, r["pairs"]), strict=True)),
                shifts=dict(zip(shifts, map(strings, r["scarcity"]), strict=True)))


class ResamplingTests(TestCase):
    def setUp(self):
        self.y = np.array([5., 4., 2., 1., 3., 7., 5., 6., 1., 2., 3., 4.])
        self.seq = np.array([31, 31, 2, 6, 2, 48, 31, 48, 70, 79, 81, 94])
        self.fold = np.array([0, 0, 0, 0, 0, 9, 0, 9, 9, 9, 9, 14])
        self.p = dict(a=self.y-.5, b=self.y+1., c=np.roll(self.y, 4), d=self.y.copy())
        self.pairs = [("a", "b"), ("c", "a"), ("d", "b"), ("b", "d")]
        self.shifts = [("a", "b", "c", "a"), ("a", "b", "b", "d")]

    def sample(self, **kwargs):
        return case(self.y, self.fold, self.seq, self.p, self.pairs, self.shifts, **kwargs)

    def test_all_supported_and_undefined_denominators(self):
        for t in (0., 5., 7., 8.):
            args = self.sample(t=t, draws=373)
            with mock.patch.object(primary, "evaluate", side_effect=AssertionError):
                a = check.check_case(**args)
                b = check.check_case(**args, budget=1)
            self.assertEqual(a, b)
            self.assertEqual(a["omissions"], 32)
            self.assertEqual(a["interval_checks"], 24)
            if t == 7.:
                self.assertEqual(args["pairs"]["a", "b"]["empty_deletions"], "1")
                self.assertGreater(a["empty_draws"], 0)
            if t == 8.:
                self.assertEqual(a["empty_draws"], 373)

    def test_integer_reconstruction_vs_literal_draws_across_binary64_range(self):
        x = np.array([1., np.nextafter(0., 1.), -3., -np.finfo(float).max, 0., 1.e-16,
                      -4., np.finfo(float).max, -1.e20, 7., 3., 14.])
        y = np.roll(x, 2)
        folds, seq = self.fold, self.seq
        groups = check._groups(y, 0., folds, seq)
        bits, powers = check._layout(groups, y, {"x": x})
        unit = 1 << -powers[-1]
        totals = check._totals(groups, y, {"x": x}, ["x"], bits, powers, 95, 16)
        samples = []
        for k in sorted(set(folds)):
            members = sorted(set(seq[folds == k]))
            i = np.random.default_rng([95, int(k)]).integers(len(members), size=(16, len(members)))
            samples.append(np.array(members)[i])
        rows = [np.arange(len(y))]
        for draw in np.column_stack(samples):
            rows.append(np.concatenate([np.flatnonzero(seq == s) for s in draw]))
        for j, ids in enumerate(rows):
            for metric, take in (("overall", ids), ("tail", ids[y[ids] >= 0.])):
                exact = sum(abs(Fraction(float(x[i]))-Fraction(float(y[i]))) for i in take)
                self.assertEqual(Fraction(getattr(totals["x"], metric)[j], unit), exact)
                self.assertEqual(getattr(totals[None], metric)[j], len(take))

    def test_full_registered_panels(self):
        rng = np.random.default_rng(83)
        for route in ("A", "B"):
            methods, pairs, shifts = check.public.panel(route)
            p = {name: self.y+rng.normal(size=len(self.y)) for name in sorted(methods)}
            args = case(self.y, self.fold, self.seq, p, sorted(pairs), sorted(shifts))
            result = check.check_case(**args)
            self.assertEqual((result["pairs"], result["shifts"]), (len(pairs), len(shifts)))
            self.assertLess(result["max_interval_error"], 1.e-11)

    def test_signs_around_inclusive_margins_and_paired_scarcity(self):
        ids = np.arange(2)
        for x, z in ((19., 20.), (49., 50.)):
            for epsilon in (-1.e-16, 0., 1.e-16):
                p = {"a": np.array([epsilon, 0.]), "b": np.full(2, x+z), "c": np.zeros(2)}
                args = case(np.full(2, x), ids, ids, p, [("a", "b"), ("c", "b")],
                            [("a", "b", "c", "b")])
                row = args["pairs"]["a", "b"]
                key = "boot_material" if x == 19. else "boot_protected_2pct"
                self.assertEqual(float(row[key]), float(epsilon >= 0.))
                check.check_case(**args)
                row[key] = str(np.nextafter(float(row[key]), .5))
                with self.assertRaisesRegex(ArithmeticError, key):
                    check.check_case(**args)

    def test_exact_cancellation_and_fold_crossing(self):
        y = np.tile([5., 10., 5., 5.], 2)
        fold = np.repeat([2, 7], 4)
        p = dict(a=np.tile([-1.e-16, 10., 7., 5.], 2), b=np.tile([5., 15., 5., 6.], 2))
        args = case(y, fold, np.arange(8), p, [("a", "b")], t=10., seed=83, draws=953)
        check.check_case(**args)
        args["sequence"][7] = 1
        with self.assertRaisesRegex(ValueError, "crosses"):
            check.check_case(**args)

    def test_wrong_support_or_undetectable_signed_value_is_an_error(self):
        args = self.sample()
        args["support"]["largest_high_share"] = np.nextafter(.5, 1.)
        with self.assertRaisesRegex(ArithmeticError, "largest_high_share"):
            check.check_case(**args)
        with self.assertRaisesRegex(ArithmeticError, "Unrepresentable"):
            check._divide(np.array([1], object), np.array([1 << 1076], object))

    def test_rejects_corrupted_decisions_rates_and_intervals(self):
        for name, field in (("pairs", "deletion_passes"), ("pairs", "robust"),
                            ("pairs", "worst_delta_tail"), ("pairs", "max_influence"),
                            ("pairs", "boot_joint"), ("pairs", "empty_draws"),
                            ("pairs", "gain_hi"), ("shifts", "nondecreasing"),
                            ("shifts", "growth_2pt"), ("shifts", "gain_shift_lo"),
                            ("shifts", "abs_gain_shift_draws"), ("shifts", "overall_shift_hi")):
            with self.subTest(field=field):
                args = self.sample()
                row = next(iter(args[name].values()))
                value = float(row[field])
                row[field] = np.nextafter(value, 2.) if field == "boot_joint" else value+1.
                with self.assertRaises(ArithmeticError):
                    check.check_case(**args)
        with self.assertRaisesRegex(ArithmeticError, "lower scarcity"):
            # Exact lower interpolation at rank 1/40 gives zero.
            check._check_lower([-1, 39], [40, 40], 1.e-18)


class ReleaseTests(TestCase):
    def test_missing_or_unverified_fingerprints_never_load_private_inputs(self):
        pins = dict(seal_a="a"*64, aggregate_a="b"*64)
        with mock.patch.object(check.public, "verify", side_effect=ValueError("unreleased")) as proof:
            with self.assertRaisesRegex(ValueError, "missing"):
                check.verify("B", seal_b="d"*64, **pins)
            with self.assertRaisesRegex(ValueError, "missing"):
                check.verify("A", seal_a=None, aggregate_a="e"*64)
            proof.assert_not_called()
            with self.assertRaisesRegex(ValueError, "unreleased"):
                check.verify("A", **pins)
            proof.assert_called_once()

    def test_changed_release_or_mismatched_cohort_blocks_the_panel(self):
        from experiments import wave_score as reader
        pins = dict(seal_a="a"*64, aggregate_a="b"*64, tags=["stead"])
        data = (np.array([5.]), 5., np.array([0]), np.array([1]), np.array([2]), np.array([True]))
        with (mock.patch.object(check.public, "verify"),
              mock.patch.object(check.public, "load_tag", return_value=[]),
              mock.patch.object(check.public, "fingerprint", return_value="e"*64) as digest,
              mock.patch.object(reader, "locks", return_value={("stead", 0, 1): {"targets": "other"}}),
              mock.patch.object(reader, "raw", return_value=data) as raw,
              mock.patch.object(reader, "panel", side_effect=AssertionError) as panel):
            with self.assertRaisesRegex(ValueError, "Aggregate changed"):
                check.verify("A", **pins)
            raw.assert_not_called()
            digest.return_value = pins["aggregate_a"]
            with self.assertRaisesRegex(ValueError, "Target binding"):
                check.verify("A", **pins)
            panel.assert_not_called()

    def test_mocked_fallback_checks_both_pins_and_returns_only_case_summaries(self):
        from experiments import wave_score as reader
        from pathlib import Path
        pins = dict(seal_a="a"*64, aggregate_a="b"*64, seal_b="c"*64, aggregate_b="d"*64)
        y = np.array([5., 6., 7., 4., 3., 4., 2.])
        seq = np.arange(len(y))
        fold = seq % 5
        data = (y, 5., fold, seq, seq, y > 0)
        predictions = {"first": y-.5, "second": y+.9}
        args = case(y, fold, seq, predictions, [("first", "second")], seed=28313, draws=2000)
        tag = "stead"
        tables = {"support": {(tag, t): args["support"] for t in check.public.TIME},
                  "pairs": {(tag, t)+k: row for t in check.public.TIME for k, row in args["pairs"].items()},
                  "scarcity": {}}
        locks = {(tag, f, t): {"targets": reader.seal.target_binding(*data)}
                 for f in range(5) for t in check.public.TIME}
        with (mock.patch.object(check.public, "verify") as proof,
              mock.patch.object(check.public, "load_tag", return_value=tables),
              mock.patch.object(check.public, "panel", return_value=(set(predictions), {}, {})),
              mock.patch.object(check.public, "fingerprint", side_effect=["b"*64, "d"*64]),
              mock.patch.object(reader, "locks", return_value=locks) as lookup,
              mock.patch.object(reader, "raw", return_value=data),
              mock.patch.object(reader, "panel", return_value=predictions) as panel):
            rows = check.verify("B", tags=[tag], **pins)
        proof.assert_called_once_with("B", Path("results"), **pins)
        self.assertEqual([call.args[1:] for call in lookup.call_args_list], [("A", "a"*64), ("B", "c"*64)])
        self.assertEqual([r["seconds"] for r in rows], [1, 3, 5])
        self.assertEqual(panel.call_count, 3)
        for row in rows:
            self.assertEqual(row["rate_checks"], 3)
            self.assertTrue(all(isinstance(v, (float, int, str)) for v in row.values()))
            self.assertTrue(set(row.values()).isdisjoint(predictions))
