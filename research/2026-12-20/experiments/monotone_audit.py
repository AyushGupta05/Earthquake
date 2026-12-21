"""P120. Hindsight controls allowing any increasing transform of one score."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.monotone_core import Problem
from experiments.stratified_audit import (TRIO, CUTOFF, DURATIONS, PERIODS, TAG, THRESHOLDS,
                                          source_data, transfer_data)
from experiments.stratified_oracle import populations


def menu():
    for score in (*TRIO, "P58_anchor", "P58_unwarped", "P58"):
        yield "records", score, np.inf
    for k in (1., 2.):
        yield "records", "pool", k
    for scope in ("low", "events"):
        yield scope, "pool", np.inf


def compare(scores, y, q, w, fold, k):
    p = Problem(scores, y, q, w, fold, k)
    v = p.solve()
    delta = np.einsum("ij,i->j", w, abs(v.f-y)-abs(q-y))
    np.testing.assert_allclose(delta, v.delta, atol=1.e-9, rtol=1.e-10)
    if abs(v.upper-delta.max()) > 1.e-9:
        raise ArithmeticError("Inconsistent upper bound")
    knots, tied, jumps, outside = 0, 0, 0, 0
    values = v.f[p.order]
    for s in p.parts:
        dx, df = np.diff(p.x[s]), np.diff(values[s])
        if (df[dx == 0.] != 0.).any() or (df < -2.e-11).any():
            raise AssertionError("Not a single nondecreasing map")
        if np.isfinite(k) and (df > k*dx+2.e-11).any():
            raise AssertionError("Excessive calibration slope")
        tied += int((dx == 0.).sum())
        knots += 1+int((df > 0.).sum())
        jumps += int((df > .1).sum())
        outside += int(((values[s] < p.y[s].min()-1.e-10)
                        | (values[s] > p.y[s].max()+1.e-10)).sum())
    if outside:
        raise AssertionError("Optimized beyond the response range")
    return dict(lower=v.lower, upper=v.upper, first=delta[0], high=delta[1],
                price=v.price, gap=v.upper-v.lower, resolved=v.upper-v.lower <= 2.e-6,
                status=v.status, prices=v.steps, worst_scalar_gap=v.scalar_gap,
                values=knots, ties=tied, jumps=jumps)


def evaluate(inputs, tag, scale, t, prefix, dest):
    points, target, y, fold, weight, event, _ = inputs
    weights = {scope: populations(y, t, weight, low=scope == "low",
                                 events=event if scope == "events" else None)
               for scope in ("records", "low", "events")}
    start = monotonic()
    rows = []
    for j, d in enumerate(DURATIONS):
        bounds = {}
        for scope, score, k in menu():
            x = target[:, j] if score == "P58" else points[score][:, j]
            rec = compare(x, y, target[:, j], weights[scope], fold, k)
            rows.append(dict(catalogue=tag, scale=scale, seconds=d, scope=scope, score=score,
                             slope="unlimited" if np.isinf(k) else str(int(k)), **rec))
            if score == "P58" and rec["lower"] > 5.e-9:
                raise AssertionError("Positive control failed")
            if score == "pool" and scope == "records":
                bounds[k] = rec
            print(prefix, d, scope, score, k, rec["status"], rec["prices"],
                  round(monotonic()-start, 2), flush=True)
        for small, large in ((1., 2.), (1., np.inf), (2., np.inf)):
            if bounds[small]["upper"]+5.e-9 < bounds[large]["lower"]:
                raise AssertionError("Impossible nesting of slope-restricted controls")
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/(prefix+"_frontier.csv"), index=False, float_format="%.17g")


def run(a):
    dest = a.results/"monotone"/a.scale
    if a.scale in PERIODS:
        if a.tags or a.study is None:
            raise ValueError("Use both regions with the upstream directory")
        for k in a.folds:
            for region in ("nc", "sc"):
                inp = transfer_data(a.root, a.results, a.study, a.scale, region, k)
                evaluate(inp, TAG, a.scale, 5., f"{region}_fold{k}", dest)
    else:
        for tag in a.tags or list(THRESHOLDS):
            evaluate(source_data(a.root, a.results, tag, a.scale), tag, a.scale,
                     CUTOFF[tag], tag, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--study", type=Path)
    p.add_argument("--scale", choices=("archive", "pilot", "full", *PERIODS), required=True)
    p.add_argument("--folds", type=int, nargs="+", choices=range(5), default=[0])
    p.add_argument("--tags", nargs="+", choices=(*THRESHOLDS, TAG))
    with threadpool_limits(1):
        run(p.parse_args())
