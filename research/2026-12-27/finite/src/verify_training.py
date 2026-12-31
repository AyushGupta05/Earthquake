"""Independent audit of TRAINING.md. Run with RESULTS and optional data folder.

No imports from the training code. With the input, replay all primary
decisions with integer coefficients and verify the resulting comparisons.
"""
import csv
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import NormalDist
import sys

import numpy as np


def load(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check(a, b, tol=2e-9):
    if not isclose(float(a), float(b), abs_tol=tol, rel_tol=0.):
        raise ArithmeticError((a, b))


def aggregates(path):
    table = load(path/"training_scores.csv")
    index = {(int(t["size"]), t["class"], t["rule"]): t for t in table}
    assert len(index) == len(table) == 147
    for (b, family, k), t in index.items():
        assert b in (4, 16, 64) and int(t["groups"])*b == 16384 and int(t["reps"]) == 512
        assert 0 <= float(t["accuracy_pct"]) <= 100 and float(t["accuracy_se"]) >= 0
        check(float(t["accuracy_pct"])+float(t["regret_pp"]),
              index[b, family, "hindsight"]["accuracy_pct"])
        for ref in ("two_count", "unlinked_share", "truth", "groups_count"):
            base = index[b, family, ref]
            check(float(t["accuracy_pct"])-float(base["accuracy_pct"]), t["gain_vs_"+ref])
            left, right = float(t["accuracy_se"]), float(base["accuracy_se"])
            err = float(t["se_vs_"+ref])
            assert abs(left-right)-2e-9 <= err <= left+right+2e-9
    design = load(path/"training_design.csv")
    assert len(design) == 3
    for row in design:
        check(row["precision_pct"], 100/int(row["size"]), 6*float(row["precision_se"]))
    gain = load(path/"training_primary.csv")
    assert {(r["class"], r["reference"]) for r in gain} == {
        (k, v) for k in ("threshold", "lookup") for v in ("two_count", "unlinked_share")}
    assert len(gain) == 4
    for t in gain:
        row = index[64, t["class"], "cycles_count"]
        check(t["gain_pp"], row["gain_vs_"+t["reference"]])
        check(t["se"], row["se_vs_"+t["reference"]])
        half = NormalDist().inv_cdf(.99375)*float(t["se"])
        check(t["lower"], float(t["gain_pp"])-half, 3e-9)
        check(t["upper"], float(t["gain_pp"])+half, 3e-9)
        assert int(t["win"]) == int(float(t["gain_pp"]) >= .1 and float(t["lower"]) > 0)
    print("Checked 147 method rows, three designs and four primary contrasts")
    return index


def columns(folder):
    import pandas as pd

    path = folder/"flights.csv"
    if sha256(path.read_bytes()).hexdigest() != (
            "b791a2590c9167aa0bd3cb45af3f64101180878cf088c183eae4011e3a654f42"):
        raise ValueError("unexpected archive")
    df = pd.read_csv(path, usecols=["month", "dest", "distance", "air_time"])
    df = df.loc[df.month.between(1, 5)].dropna()
    df = df.loc[(df.distance > 0) & np.isfinite(df.distance) & np.isfinite(df.air_time)]
    groups = pd.factorize(df.dest)[0]
    values = np.vstack((df.distance, groups, np.where(df.air_time < 180, -1, 1))).astype(np.int64)
    return values[:, df.month < 5], values[:, df.month == 5]


def signed_weights(y, a, b):
    # Compute components using the bipartite graph on the two separate files.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(y)
    u, v = np.tile(np.arange(n), 2), np.r_[a, b]+n
    graph = coo_matrix((np.ones(2*n), (u, v)), shape=(2*n, 2*n))
    _, links = connected_components(graph, directed=False)
    sy = np.bincount(links[n:], weights=y)[links[:n]].astype(np.int64)
    size = np.bincount(links[n:])[links[:n]]
    h = int((a == b).sum())
    t = int(y.sum())
    L = int(size.sum())
    # Per-row integer numerator. The additional m in each denominator
    # accounts for the empirical mean of h in the product of margins.
    numer = n*(n-1)*(n*sy-size*t)-(n-1)*n*int(sy.sum())+(n+h-2)*L*t
    yield "cycles_count", numer, (n-1)*n*n*L
    yield "two_count", n*(n-1)*(y[a]+y[b])+2*(h-n)*t, 2*(n-1)*n*n


def replay(index, folder):
    train, test = columns(folder)
    n, b = 16384, 64
    assert train.shape == (3, 105475) and test.shape == (3, 28128)
    d, g, t = test
    width = int(max(train[1].max(), g.max()))+1
    freq = np.bincount(g, weights=t, minlength=width)
    sorted_test = np.argsort(d)
    # Errors of predicting all positive then turning each distance bin negative.
    errors = (t < 0).sum()+np.r_[0, np.cumsum(t[sorted_test])]
    evidence = {}
    for rep in range(512):
        def random(stream):
            return np.random.Generator(np.random.PCG64([2026123119, rep, stream]))

        rng = random(b)
        ix = random(0).choice(train.shape[1], size=n, replace=False)[rng.permutation(n)]
        miles, places, labels = train[:, ix]
        a, c = (rng.permuted(np.arange(n).reshape(-1, b), axis=1).flatten() for _ in range(2))
        rank = np.argsort(miles)
        cuts = np.r_[0, np.flatnonzero(np.diff(miles[rank]))+1, n]
        offsets = np.r_[0, np.searchsorted(d[sorted_test], miles[rank][cuts[1:-1]]), len(t)]

        def threshold(chosen):
            return 100*(1-errors[offsets[chosen]].mean()/len(t))

        gap = np.abs(n-cuts-(labels > 0).sum())
        unlinked = threshold(gap == gap.min())
        for kind in ("threshold", "lookup"):
            evidence.setdefault((kind, "unlinked_share"), []).append(unlinked)
        absent = np.bincount(places, minlength=width) == 0
        for k, z, den in signed_weights(labels, a, c):
            # Check possible overflow before any accumulation in int64.
            assert sum(abs(int(v)) for v in z) < 2**62
            cost = np.r_[0, z[rank].cumsum()][cuts]
            good = cost-cost.min() <= den//(2*10**10)
            evidence.setdefault(("threshold", k), []).append(threshold(good))
            vote = np.zeros(width, dtype=np.int64)
            np.add.at(vote, places, z)
            pred = np.where(np.abs(vote) <= den//10**10, 0, np.sign(vote))
            pred[absent] = np.sign(labels.sum())
            utility = 50*(1+freq.dot(pred)/len(t))
            evidence.setdefault(("lookup", k), []).append(utility)
    for (family, k), out in evidence.items():
        r = index[64, family, k]
        check(np.mean(out), r["accuracy_pct"])
        check(np.std(out, ddof=1)/np.sqrt(512), r["accuracy_se"])
        diff = np.subtract(evidence[family, "cycles_count"], out)
        if k != "cycles_count":
            c = index[64, family, "cycles_count"]
            check(diff.mean(), c["gain_vs_"+k])
            check(diff.std(ddof=1)/np.sqrt(512), c["se_vs_"+k])
    print("Integer replay passed for 512 panels, both classes and all primary rules")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: verify_training.py RESULTS [INPUT_DIRECTORY]")
    idx = aggregates(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        replay(idx, Path(sys.argv[2]))
