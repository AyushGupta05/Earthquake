"""Post hoc accounting for already fixed paired risks. Does not fit or select predictions."""
from __future__ import annotations

import argparse
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import decision_verify as dv


TASKS = {"earthquake":tuple(dv.EARTH), "scale":("geofon", "chile"),
         "time":dv.TABULAR, "shuffle":dv.TABULAR}
METHODS = sorted({"P268", *(k for name, refs in dv.PRIMARY.items() for k in (name, *refs))})
RULES = ("empirical", "bonferroni", "pareto")
OUT = dv.PUBLIC/"diagnostics"


def change(y, group, cutoff, a, b):
    if (y.ndim != 1 or any(v.shape != y.shape for v in (group, a, b)) or not np.isfinite(cutoff)
            or not all(np.isfinite(v).all() for v in (y, a, b))):
        raise ValueError("Unmatched observations")
    high, equal, above = y >= cutoff, y == cutoff, y > cutoff
    n, h, t = len(y), int(high.sum()), int(equal.sum())
    if not 0 < h < n:
        raise ValueError("Both strata must have support")
    d = abs(y-a)-abs(y-b)
    lo, at, hi = fsum(d[~high]), fsum(d[equal]), fsum(d[above])
    all_mean, large = fsum(d)/n, fsum(d[high])/h
    small, p = lo/(n-h), h/n
    residual = max(abs(all_mean-(lo+at+hi)/n), abs(large-(at+hi)/h))
    if residual > 1.e-13*max(1., max(abs(d))):
        raise ArithmeticError("Loss decomposition mismatch")
    strict = hi/(h-t) if h > t else np.nan
    needed = small/(small-large) if large < 0. < small else np.nan
    return dict(n=n, high=h, prevalence=p, cutoff=cutoff, delta=all_mean, delta_high=large,
                below=small, below_limit=-large*h/(n-h), break_even=needed,
                high_blocks=len(np.unique(group[high])), at_cutoff=t,
                cutoff_blocks=len(np.unique(group[equal])), at_mean=at/t if t else np.nan,
                at_contribution=at/h, above=h-t, above_mean=strict, above_contribution=hi/h,
                changed_high_sign=(np.sign(strict) != np.sign(large)) if h > t else None,
                reconstruction_error=residual)


def usage(info, forecasts):
    plans = [v for v in info["selection"] if v["method"] == "P274"]
    if len(plans) != 1 or plans[0]["mode"] != "distance":
        raise ValueError("Find one P274 calibration plan")
    row = plans[0]
    b = row["beta"]
    share = (1.-b)*row["first"].startswith("price_")+b*row["second"].startswith("price_")
    if not 0. <= b <= 1. or share != row["price_share"]:
        raise ValueError("Incorrect distribution weight")
    choices = {r["method"]:r["selected"] for r in info["risk"]}
    if set(choices) != set(RULES) or len(info["risk"]) != len(RULES):
        raise ValueError("Unexpected risk log")
    base = forecasts["P274"]
    if base.shape != (info["count"],) or any(a.shape != base.shape for a in forecasts.values()):
        raise ValueError("Mismatched folds")
    for key in RULES:
        if choices[key] == "pool" and not np.array_equal(forecasts[key], forecasts["pool"]):
            raise ArithmeticError("Pool action changed")
    return dict(n=len(base), distribution_share=share, uses_distribution=share > 0.,
                changed_point=int(np.sum(base != forecasts["P268"])),
                changed_crps=int(np.sum(base != forecasts["P274_crps"])), **choices)


def load(stage, tag):
    folder = dv.PUBLIC/stage
    if stage in ("time", "shuffle"):
        info = dv.read(folder/(tag+".json"))
        y, threshold, group, values = dv.shift(stage, tag)
        t = info["identity"]["threshold"]
        np.testing.assert_array_equal(y >= t, y >= threshold)
        table = dict(values)
        yield 0, y, group, t, table, [dict(fold=-1, **usage(info, table))]
        return
    with np.load(Path(".cache")/tag/"meta.npz", allow_pickle=False) as meta:
        y, fold, group = meta["mag"].astype(float), meta["fold"], meta["cluster"]
    if fold.shape != y.shape or set(fold) != set(range(5)):
        raise ValueError("Unexpected earthquake assignments")
    for sec in (1, 3, 5):
        points = {k:np.full(len(y), np.nan) for k in METHODS}
        records = []
        for k in range(5):
            rows = np.flatnonzero(fold == k)
            key = f"{tag}_f{k}_s{sec}"
            info = dv.read(folder/(key+".json"))
            config = info["identity"]
            if (config["task"] != tag or config["fold"] != k or config["seconds"] != sec
                    or config["stage"] != stage or config["threshold"] != dv.EARTH[tag]):
                raise ValueError("Wrong assignment")
            data = dict(dv.predictions(stage, key, rows, set(METHODS).union(RULES)))
            records.append(dict(fold=k, **usage(info, data)))
            for name in METHODS:
                points[name][rows] = data[name]
        yield sec, y, group, dv.EARTH[tag], points, records


def run(stage):
    rows, choices = [], []
    for tag in TASKS[stage]:
        def read(kind, keys):
            frame = pd.read_csv(dv.PUBLIC/stage/f"{tag}_{kind}.csv", float_precision="round_trip")
            if not (frame.task == tag).all() or not (frame.stage == stage).all():
                raise ValueError("Inconsistent aggregate source")
            return frame.set_index(keys, verify_integrity=True)
        support = read("support", ["seconds"])
        paired = read("pairs", ["seconds", "method", "reference"])
        for sec, y, group, cut, table, records in load(stage, tag):
            header = dict(stage=stage, task=tag, seconds=sec)
            choices.extend({**header, **item} for item in records)
            if (support.at[sec, "threshold"] != cut or support.at[sec, "n"] != len(y)
                    or support.at[sec, "high"] != (y >= cut).sum() or sum(v["n"] for v in records) != len(y)):
                raise ValueError("Mismatched scoring design")
            for name, refs in dv.PRIMARY.items():
                for ref in refs:
                    result = change(y, group, cut, table[name], table[ref])
                    saved = paired.loc[sec, name, ref]
                    for key in ("delta", "delta_high", "below"):
                        np.testing.assert_allclose(result[key], saved[key], atol=1.e-10, rtol=1.e-10)
                        result[key+"_sign_change"] = np.sign(result[key]) != np.sign(saved[key])
                    for key, method in (("mae", name), ("base", ref)):
                        loss = abs(y-table[method])
                        for suffix, value in (("", loss), ("_high", loss[y >= cut])):
                            np.testing.assert_allclose(fsum(value)/len(value), saved[key+suffix],
                                                       atol=1.e-10, rtol=1.e-10)
                    rows.append(dict(**header, method=name, reference=ref, **result))
        print(stage, tag, "reconciled", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for key, items in (("changes", rows), ("usage", choices)):
        pd.DataFrame(items).to_csv(OUT/f"{stage}_{key}.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=tuple(TASKS))
    for name in parser.parse_args().stages:
        run(name)
