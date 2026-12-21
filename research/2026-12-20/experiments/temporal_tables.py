"""Small audit tables from the fixed P51 and P59 California transfers."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.fresh_summary import complete
from experiments.local_fit import PRIMARY, EXTRA
from experiments.replay import DURATIONS
from experiments.screen import HEADS
from experiments.transport_stats import BASES, METHODS


def configuration(period, split, free):
    if (period not in ("transfer", "forward") or split not in ("initial", "verified")
            or split == "initial" and (free or period != "transfer")):
        raise ValueError("The initial split is only a diagnostic for the earlier transfer")
    years = list(range(2014, 2019)) if period == "transfer" else [2024, 2025]
    scope = ["all", "clean", "exclude_related"]+[str(y) for y in years]
    if period == "forward":
        scope.append("native100")
    return ("P49" if period == "transfer" else "P58"), years, scope


def check_frame(x, code, fold, ref, methods, groups, sizes):
    rows = x[x.reference == ref]
    if (not (rows.region == code).all() or not (rows.fold == fold).all()
            or not (rows.high_n <= rows.all_n).all() or (rows.high_n < 0).any()
            or (rows.all_n <= 0).any() or not (rows.high_clusters <= rows.high_n).all()
            or not ((rows.high_n > 0) == (rows.high_clusters > 0)).all()):
        raise ValueError("Mismatched region, fold or transfer counts")
    complete(rows, ["method", "population", "threshold", "seconds"],
             product(methods, groups, (4, 5), DURATIONS))
    full = rows[rows.population == "all"]
    if (not (full.all_n == sizes[0]).all() or
            any(not (full[full.threshold == t].high_n == sizes[t]).all() for t in (4, 5))):
        raise ValueError("The ledger differs from the original transfer inventory")
    high = rows.high_n > 0
    for prefix, available in (("all", np.ones(len(rows), bool)), ("high", high)):
        fields = (prefix+"_mae", prefix+"_ref_mae", prefix+"_d")
        v = rows.loc[available, list(fields)].to_numpy(float)
        if (not np.isfinite(v).all() or (v[:, :2] < 0.).any()
                or not rows.loc[~np.asarray(available), list(fields)].isna().all().all()):
            raise ValueError("Unavailable high groups must remain unscored")
        np.testing.assert_allclose(v[:, 0]-v[:, 1], v[:, 2], rtol=0., atol=1.e-10)
    for field, suffix, available in (("point_pass", "d", high),
                                     ("leave_pass", "leave_max", rows.high_clusters > 1)):
        z = rows.loc[available, ["all_"+suffix, "high_"+suffix]].to_numpy(float)
        if (not np.isfinite(z).all() or rows.loc[available, field].isna().any()
                or not rows.loc[~available, field].isna().all()):
            raise ValueError("Missing or unsupported comparison")
        expected = (z[:, 0] <= 0.) & (z[:, 1] < 0.)
        np.testing.assert_array_equal(rows.loc[available, field].to_numpy(bool), expected)
    return rows


def checks(folder, stem, fold, code, years):
    x = pd.read_csv(folder/(stem+"_checks.csv"))
    if not (x.region == code).all() or not (x.fold == fold).all():
        raise ValueError("Different audit records")
    fields = [k for k in x if k.startswith("abs_")]
    if (not {"abs_mix", "abs_P49"} <= set(fields)
            or not np.isfinite(x[fields]).all().all() or (x[fields] < 0.).any().any()
            or x.duplicated(["year", "row", "seconds"]).any()):
        raise ValueError("Incomplete raw waveform comparison")
    table = x.groupby(["year", "seconds"], as_index=False).agg(
        samples=("row", "size"), **{k: (k, "max") for k in fields})
    complete(table, ["year", "seconds"], product(years, DURATIONS))
    if (table.samples < 3).any():
        raise ValueError("Expected at least three cases per year per deadline")
    table.insert(0, "fold", fold)
    table.insert(0, "region", code)
    return table


def extract(root, period, split, code, fold, free=False):
    key, years, groups = configuration(period, split, free)
    folder = root/period/split
    filename = ("free_" if free else "")+f"models_fold{fold}.csv"
    networks = pd.read_csv(folder/filename)
    names = product(["mix"], (*PRIMARY, *EXTRA)) if free else product(HEADS, PRIMARY)
    complete(networks, ["head", "seed"], names)
    if (not (networks.fold == fold).all() or
            not networks.sha256.str.fullmatch("[a-f0-9]{64}", na=False).all()):
        raise ValueError("Incomplete source model manifest")
    stem = f"{period}_{code}_fold{fold}"
    suffix = "" if split == "initial" else "_free" if free else "_comparison"
    x = pd.read_csv(folder/(stem+suffix+".csv"), float_precision="round_trip",
                    dtype={"point_pass": "boolean", "leave_pass": "boolean", "population": str})
    if split == "initial":
        x = x.rename(columns={"mae": "all_mae", "tail": "high_mae", "ref_mae": "all_ref_mae",
                              "ref_tail": "high_ref_mae"})
    inventory = pd.read_csv(root/(period+"_inputs.csv"))
    sizes = inventory[(inventory.region == code) & (inventory.year == 0)].set_index(
        "threshold", verify_integrity=True).n
    references = ("free15",) if free else BASES
    methods = sorted(x.method.unique())
    if not set((*BASES, *METHODS, key, *(("free15",) if free else ()))) <= set(methods):
        raise ValueError("Missing forecast or control")
    block = pd.concat([check_frame(x, code, fold, r, methods, groups, sizes)
                       for r in references], ignore_index=True)
    block.insert(0, "split", split)
    primary = block[block.method == key]
    # All comparators on the complete sample. No individual predictions or site names.
    controls = block[block.population == "all"]
    audit = checks(folder, stem, fold, code, years)
    return {"primary": primary, "controls": controls, "checks": audit, "models": networks}


def run(root, period, split, regions, folds, free):
    configuration(period, split, free)
    dest = root/"temporal"/period/split
    dest.mkdir(exist_ok=True, parents=True)
    for k, region in product(folds, regions):
        frames = extract(root, period, split, region, k, free)
        for name, frame in frames.items():
            out = f"{region}_fold{k}"+("_free" if free else "")+"_"+name+".csv"
            frame.to_csv(dest/out, index=False, float_format="%.17g")
        main = frames["primary"].query("population=='all' and threshold==5")
        print(period, split, region, k, main.groupby("reference").point_pass.sum(min_count=3).to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path("results"), type=Path)
    parser.add_argument("--period", choices=("transfer", "forward"), required=True)
    parser.add_argument("--split", choices=("initial", "verified"), default="verified")
    parser.add_argument("--folds", type=int, choices=range(5), nargs="+", default=list(range(5)))
    parser.add_argument("--regions", choices=("nc", "sc"), nargs="+", default=["nc", "sc"])
    parser.add_argument("--free", action="store_true")
    args = parser.parse_args()
    run(args.root, args.period, args.split, args.regions, args.folds, args.free)
