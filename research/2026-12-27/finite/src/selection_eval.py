"""Fixed out-of-time comparisons in VALIDATION.md. Publish only aggregate tables.

Usage: python selection_eval.py path/to/public-inputs path/to/new-output
See the study instructions for versions, input URLs and single-thread settings.
"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from selection_data import (AuthorLinker, Blocks, DESIGNS, FLIGHT_DESIGNS, PAPER_DESIGNS,
                            flights, link_model, papers, rng)
from sharp import disputed_weight
from validation import corrected


REPS, SOURCE, STEP = 512, 128, 32
TOL = 1e-10
PRIMARY = {"four_hour", "authors"}


def split(total, step=STEP):
    return [min(step, total-i) for i in range(0, total, step)]


def safe(a, b, zero=0.):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, where=b != 0, out=np.full(a.shape, zero, dtype=float))


def product(a, y):
    p, q = a.mean(axis=0), y.mean()
    return p*q+(1-p)*(1-q)


def truth(task):
    x, y = task.pred, task.y
    return {"accuracy": (x == y[:, None]).mean(axis=0),
            "balanced": (x[y == 1].mean(axis=0)+1-x[y == 0].mean(axis=0))/2}


@dataclass(frozen=True)
class Totals:
    """Sum of weights, predictions, outcomes and their products."""
    mass: np.ndarray
    x: np.ndarray
    y: np.ndarray
    xy: np.ndarray

    @classmethod
    def full(cls, x, y):
        # y is a replication by row matrix. It may contain conditional means.
        return cls(np.array([[len(x)]]), x.sum(axis=0), y.sum(axis=1, keepdims=True), y.dot(x))

    @classmethod
    def subset(cls, x, y, sel):
        flags = sel.astype(float)
        return cls(flags.sum(axis=1, keepdims=True), flags.dot(x),
                   (y*flags).sum(axis=1, keepdims=True), (y*flags).dot(x))

    def combine(self, other, w):
        return Totals(*(getattr(self, k)*(1-w)+getattr(other, k)*w
                        for k in ("mass", "x", "y", "xy")))

    def values(self):
        # Zero-mass rules tie all candidates and give no accuracy estimate.
        acc = safe(self.mass-self.x-self.y+2*self.xy, self.mass, .5)
        cov = safe(self.mass*self.xy-self.x*self.y, self.mass**2)
        return acc, 4*cov  # covariance of the corresponding signs


def linked(data, a, b, cal):
    """Sufficient statistics available to the two interfaces.

    The scorer sees predictions, flags and linked labels. Absolute ordering
    drops out of every reduction. Evaluating without a physical final shuffle
    is checked by the order-invariance tests.
    """
    return score_rows(data.pred, data.y[a], data.y[b], a == b, cal)


@lru_cache(maxsize=None)
def weights(m):
    return float(disputed_weight(m, 1)), float(disputed_weight(m, 2))


def score_rows(pred, ya, yb, equal, cal):
    m = len(pred)
    w1, w2 = weights(m)
    q1, q0 = cal
    scores = {}
    common = Totals.subset(pred, ya, equal)
    first = Totals.full(pred, ya)
    mean = first.combine(Totals.full(pred, yb), .5)
    hist = common.combine(first, q0/q1)
    for name, totals in [("first", first), ("agree", common), ("frequency", common.combine(first, .5)),
                         ("fifth", common.combine(first, .2)), ("binary", common.combine(first, w1)),
                         ("history", hist), ("two", mean), ("direct", common.combine(mean, w2))]:
        acc, cov = totals.values()
        scores[name] = acc, cov, np.where(totals.mass > 0, acc, np.nan)
    # Never consult latent aligned labels for this statistic. The empirical
    # class share is the same under every permutation of a complete list.
    chance = product(pred, ya[0])
    r = (common.mass-1)/(m-1)
    hist_rate = (common.mass*q1+(m-common.mass)*(q0/q1)*q0)/hist.mass
    for name, base, factor in [("count", "first", r), ("two_count", "two", r),
                               ("history_count", "history", (m*hist_rate-1)/(m-1))]:
        rank, estimated = corrected(scores[base][0], chance, factor)
        scores[name] = rank, scores[base][1], estimated
    return scores


def richer_blocks(x, ya, groups):
    n, m = ya.shape
    count = sum(g.shape[1] for g in groups)
    unique = np.zeros((n, m), bool)
    mean = np.empty_like(ya, dtype=float)
    easy = np.empty_like(ya, dtype=float)
    l1 = np.zeros((n, x.shape[1]))
    p = ya[0].mean()
    for g in groups:
        size = g.shape[2]
        idx = g.reshape(n, -1)
        if size == 1:
            np.put_along_axis(unique, idx, True, axis=1)
        # Totals can be computed from the two bags without any row alignment.
        ys = np.take_along_axis(ya, idx, axis=1).reshape(g.shape).sum(axis=2)
        np.put_along_axis(mean, idx, np.repeat(ys/size, size, axis=1), axis=1)
        np.put_along_axis(easy, idx, np.repeat(ys-(size-1)*p, size, axis=1), axis=1)
        # Chunk for fixed memory use when there are many singleton bags.
        for start in range(0, g.shape[1], 128):
            use = g[:, start:start+128]
            obs = ys[:, start:start+128, None]
            l1 += np.abs(x[use].sum(axis=2)-obs).sum(axis=1)/size
    out = {}
    single = Totals.subset(x, ya, unique)
    a, b = single.values()
    out["unique"] = a, b, np.where(single.mass > 0, a, np.nan)
    a, b = Totals.full(x, mean).values()
    out["all"] = a, b, a
    rank, estimates = corrected(a, product(x, ya[0]), (count-1)/(m-1))
    out["all_count"] = rank, b, estimates
    out["bag_l1"] = -l1/count, None, None
    a, _ = Totals.full(x, easy).values()
    out["easy"] = a, None, a
    return out, unique.mean(axis=1)


def richer_authors(data, linker, generator):
    # Integrate the fitted assignment law by an independent 512-draw reference.
    m, x, y = len(data.y), data.pred, data.y
    base = linker.match()
    a, b = Totals.full(x, y[base][None, :]).values()
    out = {"best_link": (a, b, a)}
    p, q, _ = linker.pair(generator, REPS//2)
    h = (p == q).sum(axis=1).mean()
    avg = y[np.vstack((p, q))].mean(axis=0, keepdims=True)
    a, b = Totals.full(x, avg).values()
    out["all"] = a, b, a
    rank, estimates = corrected(a, product(x, avg[0]), (h-1)/(m-1))
    out["all_count"] = rank, b, estimates
    return out, (base == np.arange(m)).mean()


def calibrate(linker, generator):
    """Source window only, including the reference links available at source."""
    totals = np.full(2, 2.)
    hits = np.ones(2)
    for n in split(SOURCE):
        a, b, _ = linker.pair(generator, n)
        right = a == np.arange(a.shape[1])
        for i, keep in enumerate((a == b, a != b)):
            totals[i] += keep.sum()
            hits[i] += (keep & right).sum()
    return tuple(hits/totals)


def utility(scores, clean, future):
    """Return losses and mismatch probabilities, integrating score ties exactly."""
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite model comparison")
    chosen = scores >= scores.max(axis=1, keepdims=True)-TOL
    prob = chosen / chosen.sum(axis=1, keepdims=True)
    win = clean >= clean.max()-TOL
    return np.column_stack((prob.dot(future.max()-future), prob.dot(clean.max()-clean),
                            prob.dot((~win).astype(float)), prob.dot(future)))


def assess(scores, clean, future, n):
    # Columns: later regret, validation regret, validation miss, later accuracy,
    # average absolute error of the validation accuracy estimates.
    result = {}
    for name, (a, b, est) in scores.items():
        for objective, val in (("accuracy", a), ("balanced", b)):
            if val is None:
                continue
            loss = utility(np.broadcast_to(val, (n, len(clean[objective]))),
                           clean[objective], future[objective])
            mae = np.full(n, np.nan)
            if objective == "accuracy" and est is not None:
                mae[:] = np.abs(est-clean["accuracy"]).mean(axis=1)
            result[objective, name] = 100*np.column_stack((loss, mae))
    return result


def order_stats(data, a, b):
    right = a == np.arange(len(data.y))
    marks = a == b
    fraction = marks.mean(axis=1)
    precision = right.mean(axis=1)
    n = marks.sum(axis=1)
    k = (right & marks).sum(axis=1)
    return {"precision": precision, "coverage": fraction,
            "agreement_error": np.abs(precision-fraction), "agreement_bias": fraction-precision,
            "retained_precision": safe(k, n, np.nan),
            "disputed_precision": safe(right.sum(axis=1)-k, len(data.y)-n, np.nan),
            "no_scale": (n <= 1).astype(float)}


def stack(parts):
    assert all(x.keys() == parts[0].keys() for x in parts)
    return {k: np.concatenate([u[k] for u in parts], axis=0) for k in parts[0]}


def mean_valid(x):
    valid = np.isfinite(x)
    return x[valid].mean() if valid.any() else np.nan


COLS = ("future_regret_pp", "validation_regret_pp", "miss_pct",
        "future_score_pct", "estimation_mae_pp")


def ordered_scores(design, number, task, test, model, source, cal):
    d = DESIGNS.index(design)
    stream = rng(2, d, number)
    standard = np.arange(task.pred.shape[1]) == 4
    rich = {"default": (standard, standard, None),
            "source": (source["accuracy"], source["balanced"], source["accuracy"][None])}
    info = dict(design=design, episode=task.name, future=test.name)
    matches = dict(**info, m=len(task.y), future_m=len(test.y),
                   candidates=task.pred.shape[1], prevalence_pct=100*task.y.mean(),
                   future_prevalence_pct=100*test.y.mean(),
                   historical_common_pct=100*cal[0], historical_disputed_pct=100*cal[1])
    if model is None:
        linker = Blocks(task.keys, design)
    else:
        linker = AuthorLinker(task.keys, model, design == "initials", rng(3, d, number))
        more, hit = richer_authors(task, linker, rng(4, d, number))
        rich.update(more)
        matches["best_link_precision_pct"] = 100*hit
    # The evaluator holds the reference labels, unavailable to score_rows.
    clean, future = truth(task), truth(test)
    rich["gold"] = clean["accuracy"], clean["balanced"], clean["accuracy"][None]
    rich["hindsight"] = future["accuracy"], future["balanced"], None
    batches, comparisons = [], []
    for n in split(REPS):
        a, b, groups = linker.pair(stream, n)
        row = order_stats(task, a, b)
        scores = linked(task, a, b, cal)
        if groups is not None:
            more, unique = richer_blocks(task.pred, task.y[a], groups)
            scores.update(more)
            row["unique"] = unique
        batches.append(row)
        comparisons.append(assess(scores, clean, future, n))
    rec = stack(comparisons)
    rec.update(assess(rich, clean, future, REPS))
    for key, value in stack(batches).items():
        matches[key+"_pct"] = 100*mean_valid(value)
    return rec, info, matches


def rows(data, info):
    for (metric, rule), arr in sorted(data.items()):
        out = dict(**info, metric=metric, rule=rule)
        for k, col in enumerate(COLS):
            out[col] = mean_valid(arr[:, k])
        yield out


def paired(episodes, design):
    # The unit here is the entire vector of assignments across the fixed windows.
    # Intervals cover Monte Carlo variation, not external population uncertainty.
    critical = NormalDist().inv_cdf(1-.05/8)
    for key in sorted(episodes[0]):
        metric, base = key
        if base == "count":
            continue
        gain = np.stack([rec[key][:, 0]-rec[metric, "count"][:, 0] for rec in episodes])
        primary = design in PRIMARY and metric == "accuracy" and base in {"first", "agree"}
        draws = gain.mean(axis=0)
        se = draws.std(ddof=1)/np.sqrt(REPS)
        avg = draws.mean()
        lo, hi = avg-critical*se, avg+critical*se
        means = gain.mean(axis=1)
        loo = (means.sum()-means)/(len(means)-1)
        passed = bool(avg >= .1 and lo > 0 and loo.min() > 0)
        yield dict(design=design, metric=metric, reference=base,
                   gain_pp=avg, mc_se_pp=se, omit_low_pp=loo.min(), omit_high_pp=loo.max(),
                   better=int((means > TOL).sum()), equal=int((abs(means) <= TOL).sum()),
                   worse=int((means < -TOL).sum()), primary=primary,
                   adjusted_low_pp=lo if primary else np.nan, adjusted_high_pp=hi if primary else np.nan,
                   decision=("pass" if passed else "fail") if primary else "descriptive")


def analyze(folder):
    coverage, windows, estimates, comparisons = [], [], [], []
    for domain in ("flights", "papers"):
        if domain == "flights":
            source, experiments, fit_size, count = flights(folder)
            designs = FLIGHT_DESIGNS
        else:
            source, experiments, past, count = papers(folder)
            fit_size = sum(map(len, past))
            designs = PAPER_DESIGNS
        for design in designs:
            d = DESIGNS.index(design)
            if domain == "flights":
                source_link = Blocks(source.keys, design)
                model = None
            else:
                model = link_model(past, design == "initials")
                source_link = AuthorLinker(source.keys, model, design == "initials", rng(0, d))
            cal = calibrate(source_link, rng(1, d))
            prior = truth(source)
            episodes = []
            for i, (task, test) in enumerate(experiments):
                rec, info, match = ordered_scores(design, i, task, test, model, prior, cal)
                episodes.append(rec)
                coverage.append(dict(**match, fit_m=fit_size, calibration_m=len(source.y),
                                     total_eligible=count))
                windows.extend(rows(rec, info))
            record = stack(episodes)
            estimates.extend(rows(record, {"design": design}))
            comparisons.extend(paired(episodes, design))
            print("Completed", design, len(episodes), "episodes", flush=True)
    return dict(selection_links=coverage, selection_windows=windows, selection_scores=estimates,
                selection_gains=comparisons)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("outputs", type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    args.outputs.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        result = analyze(args.inputs)
    for key, content in result.items():
        pd.DataFrame(content).to_csv(args.outputs/(key+".csv"), index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
