"""Check a matched P67 evaluation and summarize each deadline without pooling failures."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.fresh_split import BUDGETS
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.screen import HEADS


TARGETS = ("P58", "P66")
COMPARATORS = ("mix", "pool", "eqdgr", "mixdgr", "ordinary", "free15")
DATASETS = ("geofon", "chile", "instance", "stead", "cwa")


def complete(table, keys, expected):
    found = list(table[list(keys)].itertuples(index=False, name=None))
    if len(found) != len(set(found)) or set(found) != set(expected):
        raise ValueError("Missing, duplicated or unexpected rows for "+", ".join(keys))


def check_fits(tag, scale, networks, fits, splits, station):
    if scale not in ("pilot", "full"):
        raise ValueError("Smoke results cannot be scored")
    spec = BUDGETS[scale]
    complete(splits, ["testfold"], [(i,) for i in range(5)])
    expected = [(i, h, s, h) for i, h, s in product(range(5), HEADS, spec.seeds)]
    expected.extend((i, "mix", s, "free15") for i, s in product(range(5), spec.more))
    complete(networks, ["fold", "head", "seed", "ensemble"], expected)
    if (not (networks.epochs == spec.epochs).all() or
            not np.isfinite(networks[["start", "end", "parameters"]]).all().all() or
            not (networks.parameters > 0).all()):
        raise ValueError("Incomplete training run")
    complete(fits, ["fold", "seconds"], product(range(5), DURATIONS))
    count = station.groupby(["fold", "seconds"]).size().reset_index(name="n")
    complete(count, ["fold", "seconds"], product(range(5), DURATIONS))
    if (count.n.nunique() != 1 or not np.isfinite(station[["mix", *TARGETS]]).all().all()
            or (station[["mix", *TARGETS]] < 0.).any().any()):
        raise ValueError("Unequal or invalid single station checks")
    for frame in (splits, station):
        if not (frame.catalogue == tag).all() or not (frame.scale == scale).all():
            raise ValueError("Different experiments")
    for s in splits.itertuples():
        q = fits[fits.fold == s.testfold]
        z = networks[networks.fold == s.testfold]
        if (s.testfold == s.calfold or s.calfold not in range(5) or
                not (q.part == s.calfold).all() or not (z.rows == s.train).all()
                or not (q.panel == s.panel).all() or not (q.high == s.panel_high).all()
                or min(s.test, s.train, s.panel) <= 0 or s.panel > s.calibration):
            raise ValueError("Inconsistent fold roles or counts")
    for frame, fields in ((networks, ("sha256", "outputs")), (fits, ("rule_sha256",))):
        if not all(frame[key].str.fullmatch("[0-9a-f]{64}", na=False).all() for key in fields):
            raise ValueError("Incomplete result digests")
    return int(splits.test.sum()), int(splits.test_high.sum())


def summarize(tag, scale, ledger, paired, n, high):
    if scale not in ("pilot", "full") or tag not in THRESHOLDS or not 0 < high <= n:
        raise ValueError("Expected a complete score and nonempty tail")
    data = ledger[ledger.method.isin((*TARGETS, *COMPARATORS))]
    complete(data, ("method", "seconds"), product((*TARGETS, *COMPARATORS), DURATIONS))
    subset = paired[paired.method.isin(TARGETS) & paired.reference.isin(COMPARATORS)]
    complete(subset, ("method", "reference", "seconds", "endpoint"),
             product(TARGETS, COMPARATORS, DURATIONS, ("all", "high")))
    if (not (data.catalogue == tag).all() or not (data.scale == scale).all() or
            not (subset.catalogue == tag).all() or not (data.records == n).all() or
            not (data.high_records == high).all() or not (data.threshold == THRESHOLDS[tag]).all()
            or not (data[["MAE", "tail_MAE"]] >= 0.).all().all() or
            not np.isfinite(data[["MAE", "tail_MAE"]]).all().all()):
        raise ValueError("Results contain mixed populations or missing scores")
    index = data.set_index(["method", "seconds"])
    audit = subset.set_index(["method", "reference", "seconds", "endpoint"])
    for method, d in product(TARGETS, DURATIONS):
        f = index.loc[(method, d)]
        for ref in COMPARATORS:
            r = index.loc[(ref, d)]
            diffs = []
            for key, metric, size in (("all", "MAE", n), ("high", "tail", high)):
                field = "MAE" if key == "all" else "tail_MAE"
                item = audit.loc[(method, ref, d, key)]
                change = float(f["d_"+ref+"_"+metric])
                if item.n != size or not np.isfinite([item.delta, change]).all():
                    raise ValueError("Unmatched paired endpoint")
                np.testing.assert_allclose(
                    [f[field], r[field], f[field]-r[field], change],
                    [item.candidate_MAE, item.base_MAE, item.delta, item.delta],
                    atol=1.e-11, rtol=0.)
                diffs.append(change)
            passed = diffs[0] <= 0. and diffs[1] < 0.
            if ref == "mix" and (not isinstance(f.point_pass, (bool, np.bool_))
                                 or passed != f.point_pass):
                raise ValueError("Comparison with the original mixture changed sign")
            yield dict(catalogue=tag, scale=scale, method=method, seconds=d, reference=ref,
                       cutoff=THRESHOLDS[tag], n=n, high=high, all_MAE=f.MAE, high_MAE=f.tail_MAE,
                       ref_MAE=r.MAE, ref_high_MAE=r.tail_MAE, d_MAE=diffs[0], d_tail=diffs[1],
                       passed=passed, nonincreasing=diffs[0] <= 0., high_improved=diffs[1] < 0.)


def catalogue(root, tag, scale):
    path = root/scale/"matched"

    def load(name):
        return pd.read_csv(path/f"{tag}_{name}.csv", float_precision="round_trip")

    n, high = check_fits(tag, scale, load("network"), load("decisions"), load("splits"), load("station"))
    return list(summarize(tag, scale, load("ledger"), load("paired"), n, high))


def screen(root, tags, scale):
    if not tags or len(tags) != len(set(tags)) or not set(tags) <= set(DATASETS):
        raise ValueError("Select each included dataset exactly once")
    table = pd.DataFrame([r for t in tags for r in catalogue(root, t, scale)])
    complete(table, ("catalogue", "method", "reference", "seconds"),
             product(tags, TARGETS, COMPARATORS, DURATIONS))
    overview = table.groupby(["method", "reference"], as_index=False).agg(
        passed=("passed", "sum"), total=("passed", "size"),
        worst_MAE_change=("d_MAE", "max"), worst_tail_change=("d_tail", "max"))
    overview["all_five_pass"] = (overview.total == 15) & (overview.passed == 15)
    return table, overview


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/fresh"))
    parser.add_argument("--scale", choices=("pilot", "full"), required=True)
    parser.add_argument("--tags", choices=DATASETS, nargs="+", default=DATASETS)
    args = parser.parse_args()
    scores, totals = screen(args.results, args.tags, args.scale)
    print(totals.to_string(index=False))
    print(scores.loc[~scores.passed, ["catalogue", "method", "reference", "seconds",
                                     "d_MAE", "d_tail"]].to_string(index=False))
