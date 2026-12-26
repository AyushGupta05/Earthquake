"""P253. Independent witnesses, query compression, inverse and sharp-cost checks."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.paired_shortfall import Tail, worst
from experiments.tail_edges import grid, compress, direct, Edge, edges
from experiments.tail_inverse import pair_laws, pure_law
from experiments.tail_library import transcript
from experiments.tail_complexity import maxima, pair_extremal, pure_extremal


def family(rng, m, height):
    laws = []
    for _ in range(m):
        size = rng.integers(1, 9)
        values = rng.integers(0, 9, size=size)/8. if rng.random() < .5 else rng.random(size)
        laws.append(Tail.fit(values*height, rng.integers(1, 8, size=size)))
    return laws


def direct_library(library, x):
    return np.array([min(direct(b, t) for b in library) for t in x])


def line_values(a, b, p, x):
    return np.array([direct([a, b], [float(1.-s)/p, float(s)/p]) for s in x])


def minimum_count(edge: Edge, tol):
    """Exhaust all admissible subsets on small grids."""
    x, f = edge.x, edge.f
    if len(x) < 2:
        return len(x)
    for k in range(len(x)-1):
        for chosen in combinations(range(1, len(x)-1), k):
            take = [0, *chosen, len(x)-1]
            if max(f-np.interp(x, x[take], f[take])) <= tol:
                return k+2
    raise AssertionError("Failed to cover the finite polygon")


def inverse(rng, a, b, p, h):
    x = np.r_[0., np.sort(rng.uniform(.001, .999, size=5)), 1.]
    y = line_values(a, b, p, x)
    result = pair_laws(x, y, p, h)
    if result is None:
        raise ArithmeticError("A feasible shortfall curve was rejected")
    error = max(abs(line_values(*result, p, x)-y))
    q = 1.+8.*x
    target = a.mean(1./q)
    pure = pure_law(q, target, h)
    test = 1.+8.*rng.random(21)
    error_pure = max(abs(pure.mean(1./test)-np.interp(test, q, target)))
    return max(error, error_pure)


def check_transcript(rng, exact, V, d, h):
    m = exact.points.shape[1]
    # Include interior queries. Keep only a few observations for these small LPs.
    x = exact.points[rng.choice(len(exact.loss), min(4, len(exact.loss)), replace=False)]
    interior = np.einsum('ji,ik->jk', rng.dirichlet(np.ones(len(exact.loss)), size=2), exact.points)
    x = np.vstack((x, interior))
    y = np.minimum(direct_library(V, x), h)
    lower, upper = transcript(exact, x, y, h)
    err = max(lower.maximum-d, d-upper.maximum, 0.)
    for witness in (lower, upper):
        laws = tuple(witness.laws())
        realized = np.max(exact.loss-direct_library(laws, exact.points))
        # Check the library by integrating its finite laws at every candidate knot.
        err = max(err, abs(realized-witness.maximum),
                  max(abs(direct_library(laws, x)-y)))
    return lower.maximum, upper.maximum, err


def trial(i, lp):
    rng = np.random.default_rng([253, i])
    h = float(rng.choice([.5, 1., 7.]))
    m = int(rng.integers(1, 5))
    a = family(rng, m, h)
    v = [family(rng, m, h) for _ in range(int(rng.integers(1, 4)))]
    lo = float(rng.choice([.01, .05, .2, .5, .8]))
    hi = float(rng.choice([lo, 1., rng.uniform(lo, 1.)]))
    tol = float(rng.choice([.001, .01, .05]))*h
    exact, small = grid(a, lo, hi), grid(a, lo, hi, tol)
    ref = max(worst(a, b, lo, hi).value for b in v)
    replay = direct_library([a], exact.points)
    value = direct_library(v, exact.points)
    d = np.max(replay-value)
    low, high, _ = small.interval(direct_library(v, small.points))
    err = max(abs(ref-d), max(abs(replay-exact.loss)), low-d, d-high, small.gap-tol)
    tested, borderline = 0, 0
    for e in edges(a, lo, hi):
        if len(e.x) <= 11:
            take, _ = compress(e.x, e.f, tol)
            if len(take) != minimum_count(e, tol):
                # Independent interpolation may round a tie the opposite way.
                eps = 32.*np.finfo(float).eps*h
                if not minimum_count(e, tol+eps) <= len(take) <= minimum_count(e, tol-eps):
                    raise AssertionError(f"Suboptimal chord count at {i}")
                borderline += 1
            tested += 1
    rev = inverse(rng, a[0], v[0][-1], hi, h)
    if max(err, rev) > 5.e-8*h:
        raise ArithmeticError(f"Grid or inverse mismatch at {i}: {err}, {rev}")
    row = dict(seed=i, populations=m, references=len(v), lo=lo, hi=hi, height=h,
               tolerance=tol, exact=len(exact.loss), compressed=len(small.loss),
               bound=small.gap, excess=d, missed=d-low, discrepancy=err, inverse=rev,
               enumerated=tested, near_tie=borderline)
    if lp:
        lower, upper, error = check_transcript(rng, exact, v, d, h)
        if error > 1.e-6*h:
            raise ArithmeticError(f"LP certificate failed at {i}: {error}")
        row.update(lower=lower, upper=upper, lp_error=error)
    return row


def discrete_cost(c, w, lo, hi, k):
    """Independent search over all k-tuples of kinks from a finite set.

    With two successive kinks fixed, minimizing their shared boundary's
    cost amounts to dividing the gap in proportion to square roots.
    """
    prev = w/(c-lo)
    diff = c[None, :]-c[:, None]
    root = np.sqrt(w)
    adjacent = np.divide((root[None, :]+root[:, None])**2, diff,
                         out=np.full_like(diff, np.inf), where=diff > 0.)
    for _ in range(1, k):
        prev = np.min(prev[:, None]+adjacent, axis=0)
    return float(np.min(prev+w/(hi-c)))


def constants():
    for k in (1, 2, 3, 4, 5, 7, 10, 16, 25):
        for p in (.001, .01, .025, .05, .1, .18, .33, .5, .625, .8, .95, .99, .999):
            for kind in ("pure", "pair"):
                if kind == "pair":
                    ex = pair_extremal(p, k)
                    reverse = pair_extremal(1.-p, k)
                    reflected = reverse.gap*(1.-p)/p
                    def evaluate(x):
                        return line_values(*ex.laws, p, x)
                    lo, hi = 0., 1.
                    c = np.unique(np.r_[ex.kinks, p, np.linspace(.002, .998, 240)])
                    w = np.maximum(c, p*(1.-c)/(1.-p))
                    _, ratio = maxima(ex.knots[:-1], ex.knots[1:], p)
                    np.testing.assert_allclose(np.sum(1./ratio), 1./ex.gap, rtol=1.e-8)
                else:
                    ex = pure_extremal(p, 1., k)
                    reflected = ex.gap
                    def evaluate(x):
                        return ex.laws[0].mean(1./x)
                    lo, hi = 1., 1./p
                    c = np.unique(np.r_[ex.kinks, np.geomspace(lo, hi, 242)[1:-1]])
                    w = c
                opt = discrete_cost(c, w, lo, hi, k)
                y = evaluate(ex.knots)
                gap = evaluate(ex.kinks)-np.interp(ex.kinks, ex.knots, y)
                err = max(abs(1./opt-ex.gap), abs(reflected-ex.gap), max(abs(gap-ex.gap)))
                if err > 1.e-8:
                    raise ArithmeticError(f"Failed extremal check at {k}, {p}, {kind}: {err}")
                yield dict(segments=k, p=p, kind=kind, split=ex.kind, limit=ex.gap,
                           discrete=1./opt, discrepancies=err, candidates=len(c))


def main(dest, count, lp_count):
    if count < lp_count or lp_count < 0 or count < 1:
        raise ValueError("Invalid test counts")
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(count):
        try:
            rows.append(trial(i, i < lp_count))
        except Exception as exc:
            raise RuntimeError(f"Check trial seed [253, {i}]") from exc
        if len(rows) % 128 == 0:
            print("completed", len(rows), flush=True)
    checks = pd.DataFrame(rows)
    sharp = pd.DataFrame(constants())
    checks.to_csv(dest/"finite.csv", float_format="%.17g", index=False)
    sharp.to_csv(dest/"extremal.csv", float_format="%.17g", index=False)
    print(checks[["discrepancy", "inverse", "lp_error"]].max() if lp_count
          else checks[["discrepancy", "inverse"]].max())
    print("max constant error", sharp.discrepancies.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=2048)
    parser.add_argument("--lp-count", type=int, default=256)
    parser.add_argument("--dest", type=Path, default=Path("results/tail_queries"))
    args = parser.parse_args()
    main(args.dest, args.count, args.lp_count)
