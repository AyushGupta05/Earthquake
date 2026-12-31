"""TRAINING.md. A separate task using only the public January--May segment.

With the correctly paired records held by the evaluator, shuffle training
groups and proposals. Reduce each linear objective to one signed weight per
feature row. Never use test scores to choose a rule. Public outputs contain
only aggregate comparisons and panel counts.
"""
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import NormalDist
import sys

import numpy as np

from cycles import components


DIGEST = "b791a2590c9167aa0bd3cb45af3f64101180878cf088c183eae4011e3a654f42"
MASTER = 2026123119
SIZES = (4, 16, 64)
M, REPS, K = 16384, 512, 256
TOL = 1e-10
Z = NormalDist().inv_cdf(1-.05/8)
PRIMARY = ("two_count", "unlinked_share")


def generator(i, b):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([MASTER, i, b])))


@dataclass(frozen=True)
class Rows:
    miles: np.ndarray
    dest: np.ndarray
    y: np.ndarray

    def take(self, i):
        return Rows(self.miles[i], self.dest[i], self.y[i])


def data(folder):
    path = Path(folder)/"flights.csv"
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("wrong flights file")
    train, test = [], []
    with path.open(encoding="utf-8", newline="") as f:
        table = csv.reader(f)
        names = next(table)
        month, dest, miles, air = (names.index(v) for v in ("month", "dest", "distance", "air_time"))
        for row in table:
            t = int(row[month])
            if not 1 <= t <= 5:
                continue
            if any(row[j] in {"", "NA", "NaN"} for j in (dest, miles, air)):
                continue
            d, duration = float(row[miles]), float(row[air])
            if np.isfinite(d) and d > 0 and np.isfinite(duration):
                (test if t == 5 else train).append((d, row[dest], duration >= 180))
    codes = {k: i for i, k in enumerate(sorted({r[1] for r in train}))}

    def convert(section):
        return Rows(np.array([a for a, _, _ in section]),
                    np.array([codes.get(k, len(codes)) for _, k, _ in section]),
                    np.array([1. if y else -1. for _, _, y in section]))
    return convert(train), convert(test)


@dataclass(frozen=True)
class Setup:
    # Private evaluator coordinates. permutation arrays map left to right.
    rows: np.ndarray
    first: np.ndarray
    second: np.ndarray
    third: np.ndarray

    @property
    def relative(self):
        inv = np.empty_like(self.first)
        inv[self.first] = np.arange(len(self.first))
        return inv[self.second], inv[self.third]


def setup(m, b, rng):
    # rows maps group order to random left positions. Random training order
    # means these positions also give an independent tie breaker.
    rows = rng.permutation(m)
    pos = np.arange(m).reshape(-1, b)
    return Setup(rows, *(rng.permuted(pos, axis=1).ravel() for _ in range(3)))


def calibrate(v, scale, mean_y, r):
    # v = W (Y - mean_y), scale = sum of W. This second centering is
    # essential if W has unequal row or column sums.
    return (v-v.mean())/scale+r*mean_y/len(v)


def close(part, centered, ranks, k):
    sizes = np.bincount(part)
    sizes_row = sizes[part]
    sums_row = np.bincount(part, weights=centered)[part]
    if k is not None:
        ids = np.flatnonzero(sizes > 1)
        first = np.full(len(sizes), len(part), dtype=np.intp)
        np.minimum.at(first, part, ranks)
        order = ids[np.lexsort((first[ids], -sizes[ids]))]
        covered = np.zeros(len(sizes), bool)
        covered[order[:k-2]] = True
        keep = covered[part]
        sizes_row = np.where(keep, sizes_row, 1)
        sums_row = np.where(keep, sums_row, centered)
    return sums_row, sizes_row


def proposal_weights(ya, yb, yc, q, r, ranks, G, k=K):
    """Training weights, in first-proposal row order.

    Only the two named 'true_count' controls receive G. Only 'three_count'
    and 'orbits_count' read the third proposal. The marked calculation agrees
    with a shuffled release. There is no lookup of true links here.
    """
    m = len(ya)
    a = ya.mean()
    mask = q == np.arange(m)
    H = int(mask.sum())
    rate, known = (H-1)/(m-1), (G-1)/(m-1)
    mean = .5*(ya+yb)
    common = mask*ya
    distinct = ya+yb-common
    # Use population covariance and variance, or sample versions for both.
    var = 1-a*a
    iv = ((ya-a)*(yb-a)).mean()/var if var > 0 else 0.
    out = {
        "first": ya/m, "agree": common/max(1, H), "two": mean/m,
        "union": distinct/(2*m-H),
        "first_count": (ya-a+rate*a)/m, "two_count": (mean-a+rate*a)/m,
        "union_count": calibrate(distinct-(2.-mask)*a, 2*m-H, a, rate),
        "two_iv": (mean-a+iv*a)/m if iv > 0 else np.full(m, a/m),
        "two_true_count": (mean-a+known*a)/m,
    }
    part = components(q)
    v, size = close(part, ya-a, ranks, None)
    L = int(size.sum())
    out["cycles"] = (v+a*size)/L
    out["cycles_count"] = calibrate(v, L, a, rate)
    out["cycles_equal_row"] = calibrate(v/size, m, a, rate)
    out["cycles_true_count"] = calibrate(v, L, a, known)
    limited, subsize = close(part, ya-a, ranks, k)
    out["marked_count"] = calibrate(limited, int(subsize.sum()), a, rate)
    out["three_count"] = ((ya+yb+yc)/3-a+rate*a)/m
    v, size = close(components(q, r), ya-a, ranks, None)
    out["orbits_count"] = calibrate(v, int(size.sum()), a, rate)
    return out


def comparisons(y, b, route):
    # The analyst scores both training classes with the same linear objectives.
    m, G = len(y), len(y)//b
    task = y[route.rows]
    ya, yb, yc = (task[p] for p in (route.first, route.second, route.third))
    out = proposal_weights(ya, yb, yc, *route.relative, route.rows, G)
    avg = np.repeat(task.reshape(G, b).mean(axis=1), b)
    out["groups"] = avg/m
    out["groups_count"] = (avg-task.mean()+(G-1)/(m-1)*task.mean())/m
    out["easy"] = (b*avg-(b-1)*task.mean())/m
    out["truth"] = task/m
    inv = np.empty_like(route.rows)
    inv[route.rows] = np.arange(m)
    return list(out), np.stack(list(out.values()))[:, inv], inv//b


@dataclass(frozen=True)
class Classifier:
    """Two training classes, constructed without any test information."""
    dist: np.ndarray
    cutoff: np.ndarray
    fraction: np.ndarray
    dest: np.ndarray
    majority: float
    positive: float

    @classmethod
    def define(cls, train):
        values, code, n = np.unique(train.miles, return_inverse=True, return_counts=True)
        # Unique threshold functions on the training data. The first always
        # predicts positive, including on shorter future flights.
        thresholds = np.r_[-np.inf, values[1:], np.inf]
        proportion = np.r_[1., 1.-n.cumsum()/len(code)]
        return cls(code, thresholds, proportion, train.dest,
                   np.sign(train.y.sum()), (train.y > 0).mean())

    def bag_score(self, y, group, b):
        # Increase the cutoff from below all flights to above all flights.
        # Within each bag exactly b-#positive removals improve absolute error.
        counts = np.bincount(group, weights=(y > 0))
        order = np.lexsort((self.dist, group))
        change = np.empty(len(group))
        change[order] = np.where(np.arange(len(group)) % b < b-counts[group[order]], -1., 1.)
        cost = np.r_[0., np.cumsum(np.bincount(self.dist, weights=change))]
        return -(cost+len(y)-counts.sum())/len(y)

    def select(self, names, w, y, group, b):
        # One signed coefficient vector per comparison. Retain all tied
        # thresholds and the mean prediction for each tied destination.
        threshold, lookup = {}, {}
        for name, v in zip(names, w):
            before = np.r_[0., np.cumsum(np.bincount(self.dist, weights=v))]
            threshold[name] = before[-1]-2*before
            dest_weight = np.bincount(self.dest, weights=v)
            lookup[name] = np.where(np.abs(dest_weight) <= TOL, 0., np.sign(dest_weight))
        threshold["bag_l1"] = self.bag_score(y, group, b)
        threshold["unlinked_share"] = -np.abs(self.fraction-self.positive)
        for name, criterion in threshold.items():
            threshold[name] = np.flatnonzero(criterion >= criterion.max()-TOL)
        return threshold, lookup


@dataclass(frozen=True)
class Future:
    # Only the evaluator holds this object. It is never consulted by select().
    miles: np.ndarray
    signed_before: np.ndarray
    totals: np.ndarray
    n: int

    @classmethod
    def from_test(cls, test, num_dest):
        asc = np.argsort(test.miles)
        return cls(test.miles[asc], np.r_[0., test.y[asc].cumsum()],
                   np.bincount(test.dest, weights=test.y, minlength=num_dest), len(test.y))

    def evaluate(self, rules, choices):
        threshold, lookup = choices
        # Correctness, in percent. Each array indexed by training decisions.
        length = len(self.totals)
        signed = self.signed_before[-1]
        accuracy = 50+50*(signed-2*self.signed_before[np.searchsorted(
            self.miles, rules.cutoff)])/self.n
        fixed = self.signed_before[np.searchsorted(self.miles, 1350)]
        refs = {
            "majority": 50+50*rules.majority*signed/self.n,
            "fixed_speed": 50+50*(signed-2*fixed)/self.n,
            "unlinked_share": accuracy[threshold["unlinked_share"]].mean(),
        }
        a = {k: accuracy[idx].mean() for k, idx in threshold.items()}
        seen = np.bincount(rules.dest, minlength=length) > 0
        missing = rules.majority*self.totals[~seen].sum()
        d = {}
        for k, v in lookup.items():
            u = np.zeros(length)
            u[:len(v)] = v
            d[k] = 50+50*(u @ self.totals+missing)/self.n
        a.update(refs)
        d.update(refs)
        a["hindsight"] = accuracy.max()
        d["hindsight"] = 50+50*(np.abs(self.totals[seen]).sum()+missing)/self.n
        return {"threshold": a, "lookup": d}


def panels(train, test, reps=REPS, m=M, sizes=SIZES):
    n = max(train.dest.max(), test.dest.max())+1
    future = Future.from_test(test, n)
    for i in range(reps):
        idx = generator(i, 0).choice(len(train.y), size=m, replace=False)
        sub = train.take(idx)
        rules = Classifier.define(sub)
        for b in sizes:
            route = setup(m, b, generator(i, b))
            names, w, group = comparisons(sub.y, b, route)
            choices = rules.select(names, w, sub.y, group, b)
            match = (route.first == np.arange(m)).mean()
            yield b, rules.positive, match, future.evaluate(rules, choices)


def se(v):
    return v.std(ddof=1)/np.sqrt(len(v))


def numbers(*values):
    return [f"{v:.9f}" for v in values]


def report(b, results, m=M):
    for family in ("threshold", "lookup"):
        entries = [r[2][family] for r in results]
        keys = tuple(entries[0])
        if any(tuple(e) != keys for e in entries):
            raise ValueError("controls changed")
        stats = {k: np.array([e[k] for e in entries]) for k in keys}
        for name, acc in stats.items():
            if not np.all((acc >= -TOL) & (acc <= 100+TOL)):
                raise ArithmeticError(name)
            regret = stats["hindsight"]-acc
            if name not in ("unlinked_share", "fixed_speed", "majority") and regret.min() < -TOL:
                raise ArithmeticError("outside hindsight set")
            record = [b, m//b, len(entries), family, name]
            record += numbers(acc.mean(), se(acc), regret.mean(), se(regret))
            for ref in (*PRIMARY, "truth", "groups_count"):
                delta = acc-stats[ref]
                record += numbers(delta.mean(), se(delta))
            yield record


def run(input_dir, output_dir):
    train, test = data(input_dir)
    results = {b: [] for b in SIZES}
    for b, share, hits, acc in panels(train, test):
        results[b].append((share, hits, acc))
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"training_design.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("size", "eligible_train", "may", "draw", "reps", "train_share_pct",
                    "may_share_pct", "sample_share_pct", "sample_share_se",
                    "precision_pct", "precision_se"))
        for b, rows in results.items():
            v, h = (100*np.array([r[j] for r in rows]) for j in range(2))
            w.writerow([b, len(train.y), len(test.y), M, len(rows)]+numbers(
                100*(train.y > 0).mean(), 100*(test.y > 0).mean(),
                v.mean(), se(v), h.mean(), se(h)))
    with (folder/"training_scores.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        head = ["size", "groups", "reps", "class", "rule", "accuracy_pct", "accuracy_se",
                "regret_pp", "regret_se"]
        for ref in (*PRIMARY, "truth", "groups_count"):
            head.extend(("gain_vs_"+ref, "se_vs_"+ref))
        w.writerow(head)
        for b, rows in results.items():
            w.writerows(report(b, rows))
    with (folder/"training_primary.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("size", "class", "reference", "gain_pp", "se", "lower", "upper", "win"))
        for key in ("threshold", "lookup"):
            for ref in PRIMARY:
                v = np.array([a[key]["cycles_count"]-a[key][ref] for _, _, a in results[64]])
                gain, err = v.mean(), se(v)
                lo, hi = gain-Z*err, gain+Z*err
                w.writerow([64, key, ref]+numbers(gain, err, lo, hi)+[int(gain >= .1 and lo > 0)])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: air_train.py INPUT_DIRECTORY OUTPUT_DIRECTORY")
    run(sys.argv[1], sys.argv[2])
