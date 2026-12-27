import unittest

import numpy as np

from experiments import wave_inference as wi


class PairedWaveforms(unittest.TestCase):
    seed = 28310

    def setUp(self):
        self.y = np.array([5., 4., 7., 8., 1., 2., 3., 6., 2., 2., 1., 2.])
        self.seq = np.array([97, 97, 97, 106, 65, 89, 91, 91, 11, 11, 11, 11])
        self.ev = np.array([4, 4, 9, 1, 3, 10, 15, 13, 6, 6, 6, 6])
        self.fold = np.array([9, 9, 9, 9, 9, 2, 2, 2, 2, 2, 2, 2])
        self.clean = np.arange(len(self.y)) % 3 > 0
        self.pred = {
            "A": self.y + [-1, 1, 1, 1, -1, 1, 0, -1, 0, 0, 0, 0],
            "B": self.y + [1, 0, 1, 3, 1, 0, 1, 2, 0, 1, 1, 0],
            "X": self.y + [4, 2, 3, 1, 0, 1, 0, -2, 0, 2, 1, 1],
            "Y": self.y + [1, 0, 4, 3, 2, 1, 5, -3, 1, 0, 1, 2],
        }
        self.keys = [("A", "B"), ("X", "Y")]
        self.shift = [("X", "Y", "A", "B")]

    def run_case(self, **updates):
        args = dict(y=self.y, threshold=5., fold=self.fold, event=self.ev, sequence=self.seq,
                    clean=self.clean, predictions=self.pred, pairs=self.keys, seed=self.seed,
                    draws=2000, scarcity=self.shift)
        args.update(updates)
        return wi.evaluate(**args)

    def test_small_summary_residuals_are_retained(self):
        y = np.array([5., 5.])
        self.assertEqual(wi._bias(np.array([1.e-16, 10.]), y), 5.e-17)
        event = np.arange(2)
        pred = {"A": np.array([0., 1.e-16]), "B": y.copy()}
        r = wi.evaluate(y, 5., event, event, event, np.ones(2, bool), pred, [("A", "B")],
                        seed=0, draws=2)
        for key in ("max_influence", "max_influence_tail"):
            self.assertEqual(r["pairs"][0][key], 5.e-17)

    def test_decision_underflow_is_an_error(self):
        u = np.nextafter(0., 1.)
        y = np.array([4*u, 0., 0.])
        a, b = np.array([4*u, 2*u, 2*u]), np.array([7*u, 0., 0.])
        with self.assertRaisesRegex(ArithmeticError, "underflow"):
            wi._changes(a, b, y, wi._Groups.make(np.arange(3)))

    def test_record_event_and_clean_estimands(self):
        result = self.run_case()
        support, = result["support"]
        self.assertEqual((support["events"], support["mixed_events"], support["high_events"]),
                         (8, 1, 4))
        self.assertEqual((support["sequences"], support["high_sequences"]), (6, 3))
        self.assertEqual(support["largest_high_share"], .5)
        self.assertAlmostEqual(support["effective_high_sequences"], 16./6.)
        high = self.y >= 5
        for row in result["scores"]:
            a = self.pred[row["method"]]
            loss = abs(a-self.y)
            for suffix, take in (("overall", self.y >= 0.), ("tail", high)):
                per_event = [loss[(self.ev == ev) & take].mean() for ev in np.unique(self.ev[take])]
                self.assertAlmostEqual(row["event_"+suffix], np.mean(per_event))
                self.assertAlmostEqual(row["clean_"+suffix], np.mean(loss[self.clean & take]))
                self.assertAlmostEqual(row[suffix], np.mean(loss[take]))
            self.assertEqual(row["miss"], int((a[high] < 5.).sum()))
            self.assertEqual(row["false_alarm"], int((a[~high] >= 5.).sum()))

    def test_every_sequence_deletion_matches_direct_refiltering(self):
        for pair in self.run_case()["pairs"]:
            x, y = (self.pred[pair[k]] for k in ("method", "reference"))
            loss = abs(x-self.y) - abs(y-self.y)
            cases = np.unique(self.seq)
            wins = np.ones(len(cases), bool)
            for suffix, keep in (("", self.y >= 0), ("_tail", self.y >= 5)):
                leaves = np.array([loss[keep & (self.seq != k)].mean() for k in cases])
                wins &= leaves < 0 if suffix else leaves <= 0
                mean = loss[keep].mean()
                self.assertAlmostEqual(pair["delta"+suffix], mean)
                self.assertAlmostEqual(pair["worst_delta"+suffix], leaves.max())
                self.assertAlmostEqual(pair["best_delta"+suffix], leaves.min())
                self.assertAlmostEqual(pair["max_influence"+suffix], max(abs(leaves-mean)))
            passed = loss.mean() <= 0. and loss[self.y >= 5].mean() < 0.
            self.assertEqual(pair["deletion_passes"], wins.sum())
            self.assertEqual(pair["passed"], passed)
            self.assertEqual(pair["robust"], passed and wins.all())

    def test_bootstrap_against_resampling_entire_rows(self):
        # Explicitly repeat every record of each selected sequence. Interleave
        # sparse fold IDs and unequal group sizes, including a mixed-label event.
        count = 2000
        result = self.run_case(draws=count)
        indices = []
        for k in np.unique(self.fold):
            units = np.unique(self.seq[self.fold == k])
            rng = np.random.default_rng([self.seed, int(k)])
            chosen = rng.choice(units, (count, len(units)))
            indices.append(chosen)
        rows = {k: np.flatnonzero(self.seq == k) for k in np.unique(self.seq)}
        weights = np.empty((count, len(self.y)), dtype=int)
        for i, rep in enumerate(np.concatenate(indices, axis=1)):
            ix = np.concatenate([rows[k] for k in rep])
            weights[i] = np.bincount(ix, minlength=len(self.y))
        high = weights * (self.y >= 5)
        valid = high.sum(1) > 0
        self.assertGreater(np.sum(~valid), 0)

        def assert_limits(row, name, values):
            np.testing.assert_allclose([row[name+"_lo"], row[name+"_hi"]],
                                       np.quantile(values, [.025, .975]), atol=1.e-14)
        raw = []
        for row, (m, r) in zip(result["pairs"], self.keys):
            loss = abs(self.pred[m]-self.y)
            ref = abs(self.pred[r]-self.y)
            overall = (weights * (loss-ref)).sum(1) / weights.sum(1)
            tail, base = [(high[valid]*q).sum(1)/high[valid].sum(1) for q in (loss, ref)]
            delta = tail-base
            joint = (overall[valid] <= 0.) & (delta < 0.)
            self.assertEqual(row["empty_draws"], sum(~valid))
            self.assertAlmostEqual(row["boot_joint"], joint.mean())
            self.assertAlmostEqual(row["boot_material"], (joint & (tail <= .95*base)).mean())
            draws = dict(delta=overall, delta_tail=delta, gain=1.-tail/base, log_gain=np.log(base/tail))
            for k, v in draws.items():
                assert_limits(row, k, v)
            raw.append(draws)
        shift, = result["scarcity"]
        for key, stat, sign in (("delta", "overall_shift", 1), ("delta_tail", "abs_gain_shift", -1),
                                ("gain", "gain_shift", 1), ("log_gain", "log_gain_shift", 1)):
            gap = sign*(raw[1][key]-raw[0][key])
            assert_limits(shift, stat, gap)
            self.assertEqual(shift[stat+"_draws"], len(gap))
            a, b = result["pairs"]
            self.assertAlmostEqual(shift[stat], sign*(b[key]-a[key]))

    def test_identical_resampling_when_method_and_row_order_change(self):
        before = self.run_case()
        ix = np.arange(len(self.y))[::-1]
        after = self.run_case(y=self.y[ix], fold=self.fold[ix], sequence=self.seq[ix],
                              event=self.ev[ix], clean=self.clean[ix],
                              predictions={k: v[ix] for k, v in reversed(self.pred.items())},
                              pairs=self.keys[::-1])
        self.assertEqual(before["pairs"], after["pairs"][::-1])
        self.assertEqual(before["scarcity"], after["scarcity"])

    def test_empty_and_sparse_tails(self):
        a = self.run_case(threshold=20.)
        self.assertTrue(np.isnan(a["scores"][0]["tail"]))
        empty = a["pairs"][0]
        self.assertEqual((empty["empty_draws"], empty["robust"], empty["passed"]), (2000, 0, 0))
        self.assertTrue(np.isnan(empty["boot_joint"]))
        single = self.run_case(threshold=8.)["pairs"][0]
        self.assertEqual((single["empty_deletions"], single["robust"]), (1, 0))
        self.assertGreater(single["empty_draws"], 0)
        exact = {"A": self.y.copy(), "B": self.y+1.}
        r = self.run_case(predictions=exact, pairs=[("A", "B"), ("B", "A")], scarcity=())
        best, worst = r["pairs"]
        self.assertEqual(best["gain"], 1.)
        self.assertTrue(np.isnan(best["log_gain"]))
        self.assertTrue(np.isnan(worst["gain"]))
        self.assertEqual(best["zero_method_draws"]+best["empty_draws"], 2000)
        self.assertEqual(worst["zero_reference_draws"]+worst["empty_draws"], 2000)

    def small(self, a, b, y):
        n = len(y)
        idx = np.arange(n)
        return wi.evaluate(np.array(y), 0., idx % 2, idx, idx, np.ones(n, bool),
                           {"a": a, "b": b}, [("a", "b")], seed=1, draws=512)["pairs"][0]

    def test_numerical_boundaries(self):
        # The two individual binary64 absolute errors round to the same value.
        p = self.small([1.]*4, [0.]*4, [1.e16]*4)
        self.assertEqual((p["delta"], p["robust"], p["exact_recheck"]), (-1., 1, 1))
        # Subtraction of a dominant sequence from the total rounds to zero.
        p = self.small([0., 1., 3.], [1.e20, 0., 0.], [0.]*3)
        self.assertEqual((p["passed"], p["robust"], p["worst_delta"]), (1, 0, 2.))
        for value, ok in ((19., True), (np.nextafter(19., 20.), False)):
            q = self.small([value]*4, [20.]*4, [0.]*4)
            self.assertEqual((q["passed"], q["material"]), (1, ok))
        tie = self.small([2.]*3, [2.]*3, [0.]*3)
        self.assertEqual((tie["passed"], tie["robust"], tie["material"]), (0, 0, 0))

    def test_bootstrap_ties_and_inclusive_margin(self):
        # Both draws are deterministic because the folds each contain one sequence.
        row = self.small([1.e-16, 5.], [5., 10.], [5., 5.])
        self.assertEqual((row["passed"], row["boot_joint"]), (1, 1.))
        self.assertEqual(row["delta_lo"], row["delta"])
        self.assertEqual(row["delta_tail_hi"], row["delta_tail"])
        for p, q, key in ((19., 20., "material"), (49., 50., "protected_2pct")):
            for perturbation, ok in ((-1.e-16, 0), (0., 1), (1.e-16, 1)):
                row = self.small([perturbation, 0.], [p+q]*2, [p]*2)
                self.assertEqual((row[key], row["boot_"+key]), (ok, ok))

    def test_bootstrap_replays_only_ambiguous_draws_after_first_chunk(self):
        # A rounded ordinary tie coexists with strictly improved high losses.
        # The positive residual changes some draws after the first RNG chunk.
        y = np.tile([5., 10., 5., 5.], 2)
        fold = np.repeat([2, 7], 4)
        ids = np.arange(len(y))
        a = np.tile([-1.e-16, 10., 7., 5.], 2)
        b = np.tile([5., 15., 5., 6.], 2)
        draws = 953
        pair, = wi.evaluate(y, 10., fold, ids, ids, y > 0., {"a": a, "b": b},
                            [("a", "b")], seed=83, draws=draws)["pairs"]
        picked = np.hstack([np.random.default_rng([83, k]).integers(4, size=(draws, 4))
                            for k in np.unique(fold)])
        coarse = np.array([5, -5, 2, -1])[picked].sum(axis=1)
        positive = (picked == 0).any(1)
        valid = (picked == 1).any(1)
        changed = valid & (coarse == 0) & positive
        self.assertTrue(changed[256:].any())
        passed = (coarse < 0) | ((coarse == 0) & ~positive)
        self.assertEqual(pair["boot_joint"], passed[valid].mean())
        self.assertEqual(pair["boot_protected_2pct"], pair["boot_joint"])
        self.assertEqual(pair["boot_material"], pair["boot_joint"])

    def test_invalid_inputs(self):
        fold = self.fold.copy()
        fold[0] = 2
        event = self.ev.copy()
        event[3] = 9
        for bad in (dict(fold=fold), dict(event=event), dict(clean=self.clean.astype(float)),
                    dict(draws=0), dict(seed=-3), dict(pairs=self.keys*2),
                    dict(pairs=[("A", "missing")]), dict(scarcity=[("B", "A", "X", "Y")]),
                    dict(predictions={**self.pred, "C": self.y[1:]}),
                    dict(predictions={**self.pred, "C": self.y*np.nan})):
            with self.assertRaises(ValueError):
                self.run_case(**bad)


if __name__ == "__main__":
    unittest.main()
