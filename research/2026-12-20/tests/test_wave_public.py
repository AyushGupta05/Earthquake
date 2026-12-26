"""Synthetic, in-memory fixtures for the standard-library waveform cross-check."""
from __future__ import annotations

import csv
from hashlib import sha256
import io
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments import wave_public as wp


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def draw(row, name, value):
    row[name+"_lo"] = row[name+"_hi"] = value


def pair(m, r, d=0., gain=0.):
    passed = d <= 0 and gain > 0
    material = passed and gain >= .05
    protected = passed and gain >= .02
    p = dict(method=m, reference=r, delta=d, delta_tail=-gain, gain=gain, log_gain=-math.log1p(-gain),
             passed=int(passed), material=int(material), protected_2pct=int(protected), robust=int(passed),
             deletion_passes=10*int(passed), empty_deletions=0, exact_recheck=0, exact_recheck_tail=0,
             empty_draws=0, zero_method_draws=0, zero_reference_draws=0, boot_joint=float(passed),
             boot_material=float(material), boot_protected_2pct=float(protected))
    for suffix in ("", "_tail"):
        p["best_delta"+suffix] = p["worst_delta"+suffix] = p["delta"+suffix]
        p["max_influence"+suffix] = 0.
    for k in ("delta", "delta_tail", "gain", "log_gain"):
        draw(p, k, p[k])
    return p


def shift(names):
    r = dict(zip(wp.SHIFT_KEYS, names))
    for k in ("abs_gain_shift", "overall_shift", "gain_shift", "log_gain_shift"):
        draw(r, k, 0.)
        r[k] = 0.
        r[k+"_draws"] = 2000
    r.update(nondecreasing=1, growth_2pt=0)
    return r


def documents():
    """Build both complete routes without reading or writing any project data."""
    files, design, archive, old, support = {}, {}, {}, {}, {}
    score = {k: 1. for k in wp.LOSSES}
    score.update(tail_bias=-1., miss=10, hit=0, false_alarm=0)
    original = {k: 1. for k in wp.METRICS.values()}
    original.update(high_bias=-1., miss=10, hit=0, false_alarm=0, clean_overall=1., clean_tail=1.)
    pin = lambda *s: sha256(repr(s).encode()).hexdigest()

    for label in ("A", "B"):
        prefix = label.lower()
        cells, seal = [], []
        methods, keys, shifts = wp.panel(label)
        for j, tag in enumerate(wp.CUT):
            design[tag] = (True, True, True)
            tables = {"checks": [], "support": [], "scores": [], "pairs": [], "scarcity": []}
            for t in wp.TIME:
                ids = dict(tag=tag, seconds=t)
                for f in range(5):
                    n, digest = archive[tag, f, t] = (20, pin(tag, f, t))
                    if label == "A":
                        runs, states = ((36, 111 if f else 113) if t == 1 else (33, 108))
                    else:
                        runs, states = (4, 14) if t == 1 else (2, 8)
                    seal.append(dict(**ids, fold=f, route=label, n=n, runs=runs, states=states,
                                     archive=digest, targets=pin(tag), signed=pin(tag, f, t, label)))
                old[tag, t] = {k: original for k in wp.OLD}
                counts = dict(n=100, high=10, threshold=float(wp.CUT[tag]), events=20, high_events=4,
                              sequences=10, high_sequences=2, largest_high_share=.5, folds=5, draws=2000,
                              seed=28310+j, clean_n=95)
                support[tag, t] = counts
                tables["support"].append(dict(**ids, **counts, mixed_events=0, clean_high=9,
                                              effective_high_sequences=2.))
                tables["checks"].append(dict(**ids, n=100, high=10, folds=5, methods=len(methods),
                                             comparisons=len(keys), contrasts=len(shifts), changed_signs=0,
                                             max_score_error=0., max_delta_error=0.))
                tables["scores"].extend(dict(**ids, method=k, **score) for k in sorted(methods))
                tables["pairs"].extend(dict(**ids, **pair(*k)) for k in sorted(keys))
                tables["scarcity"].extend(dict(**ids, **shift(k)) for k in sorted(shifts))
                cell = dict(**ids, candidate=wp.MAIN[label], n=100, high=10, high_sequences=2,
                            overall=1., tail=1., misses=10, false_alarms=0, tree_overall=1., tree_tail=1.,
                            tree_misses=10, tree_false_alarms=0, max_cost=0., min_gain=0.)
                cell.update(dict.fromkeys(wp.PRIMARY, 0))
                if label == "A":
                    for name in wp.TRACK:
                        cell.update({name+"_"+k: int(k == "mixed") for k in ("mixed", "both", "signal", "stable")})
                    for k in wp.CONTROL:
                        cell.update({f"{b}_gain_vs_{k}": 0. for b in wp.SIZES})
                    cell.update(scarcity_trend=0, scarcity_lower=0, scarcity_records=0, spread_increased=1)
                cells.append(cell)
            for name, rows in tables.items():
                if rows:
                    files[f"{prefix}_{tag}_{name}.csv"] = rows
        files[f"seal_{prefix}.csv"] = seal
        files[f"{prefix}_cells.csv"] = cells
        decision = dict.fromkeys(wp.PRIMARY, 0)
        decision.update(route=label, representation_catalogues=0, strict_screen=0, advance=0,
                        decision="switch_to_B" if label == "A" else "stop_models")
        if label == "A":
            for k in wp.TRACK:
                decision.update({k+"_"+s: 0 for s in ("both", "signal", "stable", "catalogues", "qualifies")})
            for k in ("trend", "lower", "records", "catalogues", "qualifies"):
                decision["scarcity_"+k] = 0
        files[f"{prefix}_decision.csv"] = [decision]
    return files, (design, archive, old, support)


def run(files, prior, route="B", **opts):
    blobs = {k: csv_bytes(v) for k, v in files.items()}

    def read(path):
        if path.name not in blobs:
            raise FileNotFoundError(path)
        return blobs[path.name]

    with patch.object(Path, "read_bytes", read), \
            patch.object(Path, "open", lambda p, **kw: io.StringIO(read(p).decode())), \
            patch.object(Path, "exists", lambda p: p.name in blobs), \
            patch.object(wp, "manifests", lambda root: prior):
        return wp.verify(route, **opts)


class PublicAudit(unittest.TestCase):
    def test_complete_routes_and_external_fingerprints(self):
        files, prior = documents()
        summary = run(files, prior)
        self.assertEqual(summary["A"]["decision"], "switch_to_B")
        self.assertEqual(summary["B"]["decision"], "stop_models")
        for route, counts in (("A", (1110, 1290, 150)), ("B", (615, 855, 0))):
            self.assertEqual(tuple(summary[route][k+"_rows"] for k in ("score", "pair", "contrast")), counts)
        with self.assertRaises(ValueError):
            run(files, prior, seal_a=summary["B"]["seal_sha256"])
        with self.assertRaises(ValueError):
            run(files, prior, aggregate_a=summary["B"]["aggregate_sha256"])
        with self.assertRaises(ValueError):
            run(files, prior, "A", seal_b=summary["B"]["seal_sha256"])

    def test_zero_losses_across_routes(self):
        files, prior = documents()
        row = next(x for x in files["b_chile_pairs.csv"] if x["reference"] == "A_pair_D")
        row["zero_reference_draws"] = 1
        with self.assertRaisesRegex(ValueError, "Zero-loss support changed"):
            run(files, prior)

    def test_known_peak_integer_bounds(self):
        files, _ = documents()
        sup = dict(files["a_chile_support.csv"][0], high_sequences=3)
        for squares in (34, 44):
            with self.assertRaisesRegex(ValueError, "Impossible sequence sum"):
                wp.check_support(dict(sup, effective_high_sequences=100/squares), {})
        for squares in (38, 42):
            wp.check_support(dict(sup, effective_high_sequences=100/squares), {})
        wp.check_support(dict(sup, high_sequences=1, effective_high_sequences=1.,
                              largest_high_share=1.), {})

    def test_wrong_comparisons_and_identities(self):
        files, prior = documents()
        for file, field, value in (("seal_a", "states", 112), ("seal_a", "archive", "0"*64),
                                   ("seal_a", "targets", "a"*64), ("a_chile_support", "seed", 28311),
                                   ("a_chile_scores", "tail_bias", .5),
                                   ("a_chile_pairs", "reference", "unexpected"),
                                   ("a_chile_pairs", "boot_joint", .123456),
                                   ("a_chile_pairs", "protected_2pct", 1),
                                   ("a_chile_pairs", "empty_draws", 1),
                                   ("a_chile_checks", "changed_signs", 1),
                                   ("a_chile_scarcity", "nondecreasing", 0),
                                   ("a_cells", "historical", 1), ("a_decision", "advance", 1)):
            row = files[file+".csv"][0]
            with self.subTest(file=file, field=field), patch.dict(row, {field: value}):
                with self.assertRaises(ValueError):
                    run(files, prior, "A")
        for name in ("P248", "A_X_mae"):
            legacy = next(r for r in files["a_chile_scores.csv"] if r["method"] == name)
            with patch.dict(legacy, clean_tail=.99), self.assertRaises(ValueError):
                run(files, prior, "A")
        carried = next(r for r in files["b_chile_scores.csv"] if r["method"] == "A_pair_D")
        carried["clean_overall"] = .99
        with self.assertRaisesRegex(ValueError, "Reused scores"):
            run(files, prior)

    def test_missing_duplicate_incomplete_and_nonfinite(self):
        files, prior = documents()
        label = "a_chile_pairs.csv"
        rows = files[label]
        for damaged in (rows[:-1], rows+[rows[0]], [*rows[:-1], dict(rows[-1], delta_tail="nan")],
                        [*rows[:-1], dict(rows[-1], gain="")], [*rows[:-1], dict(rows[-1], delta="1e-999")]):
            with patch.dict(files, {label: damaged}), self.assertRaises(ValueError):
                run(files, prior, "A")
        del files["a_chile_scarcity.csv"]
        with self.assertRaises(FileNotFoundError):
            run(files, prior, "A")

    def test_clean_and_event_totals(self):
        files, _ = documents()
        support = files["a_chile_support.csv"][0]
        score = next(r for r in files["a_chile_scores.csv"] if r["method"] == "N_pair_direct")
        scores = {"N_pair_direct": score}
        wp.check_scores(scores, support, {})
        for sample, values in (({}, dict(clean_overall=0.)),
                               ({}, dict(clean_overall=0., clean_tail=1.e-18)),
                               ({}, dict(event_tail=0.)),
                               ({}, dict(clean_tail=0.)),
                               (dict(clean_high=10), dict(clean_tail=.9)),
                               (dict(clean_high=5), dict(clean_overall=.99)),
                               (dict(clean_n=9), dict(clean_overall=1.05)),
                               ({}, dict(event_tail=2.51))):
            with self.subTest(sample=sample, values=values), patch.dict(support, sample), \
                    patch.dict(score, values), self.assertRaises(ValueError):
                wp.check_scores(scores, support, {})

    def test_only_unmixed_event_errors_partition(self):
        files, _ = documents()
        support = files["a_chile_support.csv"][0]
        row = next(r for r in files["a_chile_scores.csv"] if r["method"] == "N_pair_direct")
        scores = {"N_pair_direct": row}
        for value in (.2, .25, 4.9):
            row["event_overall"] = value
            with self.subTest(average=value), self.assertRaises(ValueError):
                wp.check_scores(scores, support, {})
        # The low-only events can hold all their error in one 75-record
        # event. This attains the smallest possible sum of event means.
        row["event_overall"] = (4.+90./75)/20
        wp.check_scores(scores, support, {})
        row["event_overall"] = .2
        with patch.dict(support, mixed_events=1):
            wp.check_scores(scores, support, {})

    def test_deletion_extrema_force_a_pass(self):
        for suffix in ("", "_tail"):
            row = pair("a", "b", gain=0. if suffix else .1)
            row.update(deletion_passes=0, robust=0)
            row["best_delta"+suffix] = -.1
            row["worst_delta"+suffix] = row["max_influence"+suffix] = .1
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                wp.check_deletions(row, 10, 2, bool(row["passed"]))
            row["deletion_passes"] = 1
            self.assertEqual(wp.check_deletions(row, 10, 2, bool(row["passed"])), 0)
        # Eight omissions leave the high records unchanged. Of the two
        # remaining omissions at least one must preserve the negative sign.
        row = pair("a", "b", gain=.1)
        row.update(best_delta_tail=-.3, worst_delta_tail=.1, max_influence_tail=.2,
                   robust=0, deletion_passes=8)
        with self.assertRaises(ValueError):
            wp.check_deletions(row, 10, 2, True)
        row["deletion_passes"] = 9
        wp.check_deletions(row, 10, 2, True)

    def test_common_overall_pass_set(self):
        row = pair("a", "b", -.1, .1)
        row.update(delta_lo=-.1, delta_hi=.1, boot_joint=.5, boot_protected_2pct=0., boot_material=0.)
        with self.assertRaises(ValueError):
            wp.check_draws(row, 2000, {})
        row.update(boot_protected_2pct=.5, boot_material=.5)
        wp.check_draws(row, 2000, {})
        # Forty draws clear the strict sign but miss the larger margins.
        row.update(boot_protected_2pct=.48, boot_material=.48)
        wp.check_draws(row, 2000, {})
        row.update(boot_material=.46)
        with self.assertRaises(ValueError):
            wp.check_draws(row, 2000, {})

    def test_log_percentiles_and_excluded_zero_losses(self):
        for value in (-1., .01, .03):
            row = pair("a", "b", -.1, .1)
            draw(row, "log_gain", value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                wp.check_draws(row, 2000, {})
        # In 1,960 draws method loss is zero. All 40 finite log ratios are
        # negative. The 2.5th and 97.5th gain percentiles can still both be 1.
        row = pair("a", "b", -.1, .1)
        row.update(zero_method_draws=1960, boot_joint=.98, boot_material=.98, boot_protected_2pct=.98)
        draw(row, "gain", 1.)
        draw(row, "delta_tail", -1.)
        draw(row, "log_gain", -math.log(2.))
        wp.check_draws(row, 2000, {})
        with patch.dict(row, boot_joint=1.), self.assertRaises(ValueError):
            wp.check_draws(row, 2000, {})
        draw(row, "gain", .9)
        with self.assertRaises(ValueError):
            wp.check_draws(row, 2000, {})
        row = pair("a", "b")
        draw(row, "log_gain", -.1)
        with self.assertRaises(ValueError):
            wp.check_draws(row, 2000, {})

    def test_log_percentile_order_statistics(self):
        row = pair("a", "b", -.1, .1)
        for lo, hi in ((1., 1.), (.06, .06), (row["log_gain_lo"], 1.)):
            with self.subTest(lo=lo, hi=hi), patch.dict(row, log_gain_lo=lo, log_gain_hi=hi), \
                    self.assertRaises(ValueError):
                wp.check_draws(row, 2000, {})
        # The two nonzero sample losses correspond to gains .1 and .9.
        # Interpolating logs and taking the log after interpolation differ.
        def f(x):
            return -math.log1p(-x)

        row.update(gain_lo=.12, gain_hi=.88, delta_tail_lo=-.88, delta_tail_hi=-.12,
                   log_gain_lo=.975*f(.1)+.025*f(.9), log_gain_hi=.025*f(.1)+.975*f(.9))
        self.assertGreater(row["log_gain_lo"], f(row["gain_lo"]))
        wp.check_draws(row, 2, {})
        # The last 50 of 2,000 gains are 1. Only the first 1,950 remain in
        # log space, shifting the percentile positions across a jump.
        row.update(gain_lo=.5, gain_hi=.5125, delta_tail_lo=-.5125, delta_tail_hi=-.5,
                   log_gain_lo=.275*f(.1)+.725*f(.5), log_gain_hi=f(.5), zero_method_draws=50)
        self.assertLess(row["log_gain_lo"], f(row["gain_lo"]))
        wp.check_draws(row, 2000, {})

    def test_bootstrap_rounding_at_inclusive_thresholds(self):
        for gain, flag in ((.02, "boot_protected_2pct"), (.05, "boot_material")):
            for value in (0., 1.):
                row = pair("a", "b", -.1, gain)
                row[flag] = value
                draw(row, "log_gain", math.nextafter(row["log_gain"], 1.-value))
                wp.check_draws(row, 2000, {})

    def test_nested_scarcity_support(self):
        k = ("a", "b", "c", "d")
        pairs = {z: pair(*z) for z in (k[:2], k[2:])}
        gains = {z: wp.span(0.) for z in pairs}
        zero = dict(a=0, b=100, c=0, d=100)
        row = shift(k)
        for g, logs in ((1800, 1900), (1900, 1800)):
            row.update(gain_shift_draws=g, log_gain_shift_draws=logs)
            with self.subTest(g=g, logs=logs), self.assertRaises(ValueError):
                wp.check_shift(row, k, pairs, gains, 2000, zero, [])
        row.update(gain_shift_draws=1800, log_gain_shift_draws=1800)
        wp.check_shift(row, k, pairs, gains, 2000, zero, [])
        zero.update(a=10, c=20)
        row.update(gain_shift_draws=1900, log_gain_shift_draws=1870)
        wp.check_shift(row, k, pairs, gains, 2000, zero, [])
        with patch.dict(row, log_gain_shift_draws=1869), self.assertRaises(ValueError):
            wp.check_shift(row, k, pairs, gains, 2000, zero, [])
        for sign in (-1., 1.):
            draw(row, "log_gain_shift", sign)
            with self.assertRaises(ValueError):
                wp.check_shift(row, k, pairs, gains, 2000, zero, [])

    def test_scarcity_intervals_use_common_draws(self):
        k = ("a", "b", "c", "d")
        pairs = {z: pair(*z) for z in (k[:2], k[2:])}
        gains = {z: wp.span(0.) for z in pairs}
        zero = dict.fromkeys(k, 0)
        row = shift(k)
        for field in ("overall_shift", "abs_gain_shift", "gain_shift", "log_gain_shift"):
            for x in (-1., 1.):
                with self.subTest(field=field, x=x), patch.dict(row, {field+"_lo": x, field+"_hi": x}), \
                        self.assertRaises(ValueError):
                    wp.check_shift(row, k, pairs, gains, 2000, zero, [])
        for x in (1., 1.e-18):
            draw(row, "gain_shift", x)
            draw(row, "log_gain_shift", x)
            with self.subTest(x=x), self.assertRaises(ValueError):
                wp.check_shift(row, k, pairs, gains, 2000, zero, [])
        # Opposite outliers in the two sets can make both endpoints
        # exceed the envelope while the shift interval still overlaps it.
        row.update(gain_shift_lo=-.1, gain_shift_hi=.1, log_gain_shift_lo=-.1, log_gain_shift_hi=.1)
        wp.check_shift(row, k, pairs, gains, 2000, zero, [])
        # A single common observation may sit in a constituent's extreme tail.
        zero.update(b=1000, d=1000)
        row.update(gain_shift_draws=1, log_gain_shift_draws=1)
        draw(row, "gain_shift", .5)
        draw(row, "log_gain_shift", math.log(2.))
        wp.check_shift(row, k, pairs, gains, 2000, zero, [])
        with patch.dict(row, gain_shift_hi=.51), self.assertRaises(ValueError):
            wp.check_shift(row, k, pairs, gains, 2000, zero, [])

    def test_impossible_positive_scarcity_lower_bound_cannot_be_counted(self):
        k = ("pilot_quarter_pair", "pilot_quarter_ordinary", "pilot_full_pair", "pilot_full_ordinary")
        pairs = {k[:2]: pair(*k[:2], gain=.13), k[2:]: pair(*k[2:], gain=.1)}
        gains = {z: wp.span(r["gain"]) for z, r in pairs.items()}
        for p in pairs.values():
            draw(p, "gain", .1)
            draw(p, "delta_tail", -.1)
            draw(p, "log_gain", -math.log1p(-.1))
            wp.check_draws(p, 2000, {})
        row = shift(k)
        row.update(gain_shift=.03, abs_gain_shift=.03, log_gain_shift=math.log(.90/.87), growth_2pt=1)
        for x in (.001, 1.e-18):
            draw(row, "gain_shift", x)
            draw(row, "log_gain_shift", x/.9)
            if x > 1.e-17:
                with self.assertRaises(ValueError):
                    wp.check_shift(row, k, pairs, gains, 2000, dict.fromkeys(k, 0), [])
            else:
                # Equal printed nonzero gains can hide a genuine tiny gap.
                wp.check_shift(row, k, pairs, gains, 2000, dict.fromkeys(k, 0), [])

        files, prior = documents()
        change = next(r for r in files["a_chile_scarcity.csv"] if tuple(r[f] for f in wp.SHIFT_KEYS) == k)
        draw(change, "gain_shift", .001)
        draw(change, "log_gain_shift", .001)
        with self.assertRaisesRegex(ValueError, "Impossible gain_shift"):
            run(files, prior, "A")

    def test_linked_changes_share_the_same_draws(self):
        changes = {k: shift(k) for k in wp.panel("A")[2]}
        wp.linked_shifts(changes, 2000)
        k = ("pilot_quarter_pair", "pilot_quarter_ordinary", "pilot_full_pair", "pilot_full_ordinary")
        for values in (dict(gain_shift_lo=.01, gain_shift_hi=.1), dict(gain_shift=.01),
                       dict(gain_shift_draws=1500)):
            with self.subTest(change=values), patch.dict(changes[k], values), self.assertRaises(ValueError):
                wp.linked_shifts(changes, 2000)

    def test_unrounded_sign_and_inclusive_boundaries(self):
        counts = dict(sequences=10, high_sequences=2, draws=2000)
        proof = dict(max_score_error=0., max_delta_error=0.)
        for d, gain in ((1.e-17, 1.e-17), (-1.e-17, 1.e-17), (0., .02), (-.1, .05), (-.1, .05000001)):
            scores = {"a": dict(overall=1.+d, tail=1.-gain), "b": dict(overall=1., tail=1.)}
            row = pair("a", "b", d=d, gain=gain)
            unresolved = []
            wp.check_pair(row, scores, counts, proof, {}, unresolved)
            self.assertEqual(len(unresolved), int(gain in (.02, .05)))
            if gain in (.02, .05):
                # The exact binary64 threshold flag can be either side of this
                # rounded gain. It remains visible as an unresolved decision.
                key = "protected_2pct" if gain == .02 else "material"
                row[key] = 0
                wp.check_pair(row, scores, counts, proof, {}, [])
            else:
                key = "material" if gain > .05 else "passed"
                row[key] = 1-row[key]
                with self.assertRaises(ValueError):
                    wp.check_pair(row, scores, counts, proof, {}, [])

    def test_inconsistent_sign_despite_small_overall_change(self):
        counts = dict(sequences=10, high_sequences=2, draws=2000)
        proof = dict(max_score_error=0., max_delta_error=0.)
        scores = {"a": dict(overall=math.nextafter(1., 2.), tail=.9), "b": dict(overall=1., tail=1.)}
        with self.assertRaisesRegex(ValueError, "contradicts marginal"):
            wp.check_pair(pair("a", "b", d=-1.e-17, gain=.1), scores, counts, proof, {}, [])

    def test_resampling_percentiles_constrain_joint_rates(self):
        row = pair("a", "b", -.1, .1)
        wp.check_draws(row, 2000, {})
        row.update(gain_lo=.005, gain_hi=.01)
        with self.assertRaisesRegex(ValueError, "contradicts percentile"):
            wp.check_draws(row, 2000, {})

    def test_exact_scarcity_boundary(self):
        names = ("a", "b", "c", "d")
        pairs = {names[:2]: pair("a", "b", gain=.06), names[2:]: pair("c", "d", gain=.04)}
        self.assertLess(.06-.04, .02)
        gains = {k: wp.span(r["gain"]) for k, r in pairs.items()}
        row = shift(names)
        row.update(gain_shift=.02, abs_gain_shift=.02, log_gain_shift=math.log(.96/.94), growth_2pt=1)
        for key in ("gain_shift", "abs_gain_shift", "log_gain_shift"):
            draw(row, key, row[key])
        unresolved = []
        wp.check_shift(row, names, pairs, gains, 2000, dict.fromkeys(names, 0), unresolved)
        self.assertEqual(unresolved, [50])
        row["nondecreasing"] = 0
        with self.assertRaises(ValueError):
            wp.check_shift(row, names, pairs, gains, 2000, dict.fromkeys(names, 0), [])

    def test_pairing_and_growth_require_both_controls(self):
        _, edges, contrasts = wp.panel("A")
        gains = {"full": .01, "half": .04, "quarter": .07, "records": .06}
        pairs = {k: pair(*k, gain=gains[k[0].split("_")[1]] if k[0].startswith("pilot_") else .1)
                 for k in edges}
        shifts = {}
        for key in contrasts:
            gap = pairs[key[:2]]["gain"] - pairs[key[2:]]["gain"]
            shifts[key] = dict(nondecreasing=int(gap >= 0.), growth_2pt=int(gap >= .02),
                               gain_shift_lo=gap)
        tree_only = wp.mechanism(pairs, shifts, (True, False, True))
        for name in ("D_signal", "D_stable", "mae_signal", "scarcity_trend", "scarcity_lower",
                     "scarcity_records"):
            self.assertEqual(tree_only[name], 1)
        self.assertEqual(tree_only["direct_signal"], 0)
        self.assertEqual(tree_only["probe_signal"], 0)
        key = ("pilot_quarter_pair", "pilot_quarter_shuffled", "pilot_full_pair", "pilot_full_shuffled")
        shifts[key]["gain_shift_lo"] = 0.
        pairs["A_pair_D", "A_shuffled_D"] = pair("A_pair_D", "A_shuffled_D", gain=.01)
        result = wp.mechanism(pairs, shifts, (True, True, False))
        self.assertEqual((result["D_both"], result["D_signal"], result["probe_signal"]), (1, 0, 1))
        self.assertEqual((result["scarcity_trend"], result["scarcity_lower"], result["scarcity_records"]),
                         (1, 0, 0))

    def test_joint_criterion_and_no_scarcity_rescue(self):
        all_fields = {k: 1 for k in wp.PRIMARY}
        all_fields.update({k+"_"+s: 1 for k in wp.TRACK for s in ("both", "stable", "signal")})
        all_fields.update(scarcity_trend=1, scarcity_lower=1, scarcity_records=1)
        cases = {key: dict(all_fields) for key in wp.CELLS}
        self.assertEqual(wp.decision("A", cases)["decision"], "replication_only")
        cases["chile", 1]["historical"] = 0
        self.assertEqual(wp.decision("A", cases)["decision"], "switch_to_B")
        cases["chile", 1]["historical"] = 1
        for tag in ("chile", "stead"):
            for sec in wp.TIME:
                cases[tag, sec]["D_signal"] = 0
                cases[tag, sec]["D_stable"] = 0
        summary = wp.decision("A", cases)
        self.assertEqual((summary["D_signal"], summary["D_catalogues"], summary["advance"]), (9, 3, 0))
        self.assertEqual(wp.decision("B", cases)["decision"], "replication_only")


if __name__ == "__main__":
    unittest.main()
