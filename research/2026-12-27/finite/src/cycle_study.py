"""Single-threaded synthetic comparisons fixed in GROUPS.md. No external files.

We simulate in first-proposal coordinates and integrate over the irrelevant
private output order. A random ranking of original left positions breaks
ties. test_cycles.py compares these shortcuts to actually shuffled files.
"""
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

from cycles import components


MASTER = 2026123107
GROUPS = 256
SIZES = (4, 16, 64)
SYMBOLS = (2, 8, 32, 128, 256, 1024)
REPS = {"sign": 4096, "pool": 1024}
GRID = np.asarray(list(product((.25, .5, .75, .875), (0, 1/64, 2/64, 3/64))))
SENS, ADV = GRID.T
FPR = (SENS-4*ADV)/3
POP = np.r_[.75+ADV, .75, .25]
TOL = 1e-10  # accuracy units


def random_source(task, b):
    return np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([MASTER, ("sign", "pool").index(task), b])))


def draw(task, G, b, rng):
    """Truth maps left positions to independent uniform positions on the right."""
    m = G*b
    pos = np.arange(m).reshape(G, b)
    truth, q, r = (rng.permuted(pos, axis=1).ravel() for _ in range(3))
    order = rng.permutation(m)  # maps a left position to its original index
    y = 2.*(rng.random(m) < (.5 if task == "sign" else .25))-1
    if task == "sign":
        x = (y[truth]*(2*(rng.random(m) < 17/32)-1))[None, :]
    elif task == "pool":
        cut = np.where(y[truth] > 0, SENS[:, None], FPR[:, None])
        x = np.empty((len(POP), m))
        x[:-2] = 2.*(rng.random(cut.shape) < cut)-1
        x[-2] = -1.
        x[-1] = 1.
    else:
        raise ValueError(task)
    return x, y, q, r, order, truth


def marked(part, order, x, y):
    """Prefix sums of the extra off-diagonal products, one vector per cycle.

    The raw sum over a square is the product of two sums. Subtract the
    diagonal already included. Centered equivalents use row and column sums.
    """
    sizes = np.bincount(part)
    idx = np.flatnonzero(sizes > 1)
    first = np.full(len(sizes), len(part), dtype=np.intp)
    np.minimum.at(first, part, order)
    take = idx[np.lexsort((first[idx], -sizes[idx]))]
    s = sizes[take]

    def totals(z):
        if z.ndim == 1:
            return np.bincount(part, weights=z)[take]
        return np.stack([np.bincount(part, weights=v)[take] for v in z])

    u, v = totals(x), totals(y)
    extra = u*v-totals(x*y)
    length = len(y)+np.r_[0, np.cumsum(s*(s-1))]

    def prefix(z):
        return np.concatenate((np.zeros((len(x), 1)), np.cumsum(z, axis=1)), axis=1)

    a, d = x.mean(axis=1)[:, None], y.mean()
    centered = extra+(s-1)*(s*a*d-u*d-v*a)
    return length, prefix(extra), prefix(centered)


def scores(task, b, x, y, q, r, order, truth):
    """Vectors in signed-product units, except bag loss and uniform choice."""
    m = len(y)
    G = m//b
    agree = q == np.arange(m)
    H = int(agree.sum())
    count = (H-1)/(m-1)
    known = (G-1)/(m-1)
    a, d = x.mean(axis=1), y.mean()
    base = a*d
    first = (x*y).mean(axis=1)
    second = (x*y[q]).mean(axis=1)
    common = (x[:, agree]*y[agree]).sum(axis=1)
    two = .5*(first+second)
    union = (2*m*two-common)/(2*m-H)
    out = {"first": first, "agree": common/max(1, H), "two": two, "union": union}
    if task == "pool":
        mid = ((x[:, agree]-a[:, None])*(y[agree]-d)).sum(axis=1)
        out.update({
            "frequency": (m*first+common)/(m+H),
            "first_count": first-base+count*base,
            "two_count": two-base+count*base,
            "union_count": (2*m*(two-base)-mid)/(2*m-H)+count*base,
            "first_true_count": first-base+known*base,
            "two_true_count": two-base+known*base,
        })

    def corrected(z, L):
        if task == "sign":
            # Here m is a power of two (at most 2**14). z is an exact
            # multiple of 1/m**2. Resolve even zero votes as integers.
            n = int(round(z[0]*m*m))*(m-1)
            n += int(L)*(H-1)*int(round(base[0]*m*m))
            return np.array([n/(m*m*int(L)*(m-1))])
        return z/L+count*base

    length, raw, centered = marked(components(q), order, x, y)
    for k in (*SYMBOLS, None):
        j = -1 if k is None else min(k-2, len(length)-1)
        name = "cycles" if k is None else f"k{k}"
        if task == "sign" or k is None:
            out[name] = (m*first+raw[:, j])/length[j]
        numerator = m*(first-base)+centered[:, j]
        out[name+"_count"] = corrected(numerator, length[j])
        if task == "pool" and k is None:
            out["cycles_true_count"] = numerator/length[j]+known*base

    # In direct access the analyst sees H even if an orbit contains fixed points.
    part = components(q, r)
    sizes = np.bincount(part)
    w = np.bincount(part, weights=y)[part]
    L = int(sizes @ sizes)
    out["orbits"] = (x*w).sum(axis=1)/L
    out["orbits_count"] = corrected(((x-a[:, None])*(w-d*sizes[part])).sum(axis=1), L)

    # Original group keys and true links are used only for richer controls.
    left = x.reshape(len(x), G, b).sum(axis=2)
    right = y.reshape(G, b).sum(axis=1)
    group = (left*right).sum(axis=1)/(m*b)
    out["groups"] = group
    out["truth"] = (x*y[truth]).mean(axis=1)
    if task == "pool":
        out.update({
            "groups_count": group-base+known*base,
            "easy": b*group-(b-1)*base,
            "bag_l1": -np.abs(left-right).mean(axis=1)/b,
            "best_constant": np.r_[np.full(len(x)-2, -1.), 1., -1.],
            "uniform": np.zeros(len(x)),
        })
    return out


def losses(task, comparisons):
    v = np.stack(list(comparisons.values()))
    if not np.all(np.isfinite(v)):
        raise ArithmeticError("nonfinite scores")
    if task == "sign":
        return np.where(v < 0, 100., np.where(v > 0, 0., 50.))
    winners = v >= v.max(axis=1, keepdims=True)-2*TOL
    p = winners/winners.sum(axis=1, keepdims=True)
    return 100*np.column_stack((p @ (POP.max()-POP), p @ (POP < POP.max())))


def summarize(task, b, reps, keys, matrix):
    average, rich = (("two", "groups") if task == "sign"
                     else ("two_count", "groups_count"))
    targets = ("error_pct",) if task == "sign" else ("regret_pp", "miss_pct")
    for i, name in enumerate(keys):
        for j, target in enumerate(targets):
            v = matrix[:, i, j]
            row = [GROUPS, b, reps, name, target]
            for z in (v, v-matrix[:, keys.index(average), j],
                      v-matrix[:, keys.index(rich), j]):
                row.extend((f"{z.mean():.9f}", f"{z.std(ddof=1)/np.sqrt(reps):.9f}"))
            yield row


def run(folder):
    Path(folder).mkdir(exist_ok=True, parents=True)
    for task, reps in REPS.items():
        with (Path(folder)/f"cycles_{task}.csv").open("w", newline="") as f:
            table = csv.writer(f, lineterminator="\n")
            table.writerow(("groups", "size", "reps", "rule", "loss", "mean", "se",
                            "minus_two", "se_minus_two", "minus_groups", "se_minus_groups"))
            for b in SIZES:
                rng = random_source(task, b)
                rows = []
                for _ in range(reps):
                    comparisons = scores(task, b, *draw(task, GROUPS, b, rng))
                    if not rows:
                        keys = tuple(comparisons)
                    elif keys != tuple(comparisons):
                        raise ArithmeticError("changed controls")
                    rows.append(losses(task, comparisons))
                table.writerows(summarize(task, b, reps, keys, np.stack(rows)))
                f.flush()
                print(task, GROUPS, b, reps, len(keys), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: cycle_study.py OUTPUT_DIRECTORY")
    run(sys.argv[1])
