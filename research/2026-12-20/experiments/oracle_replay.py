"""Check the saved P118 witnesses from forecasts, without rerunning an LP."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.stratified_audit import (TRIO, CUTOFF, DURATIONS, PERIODS, TAG, THRESHOLDS,
                                          menu, source_data, transfer_data)


TOL = 4.e-10


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(np.abs(a-b) > TOL):
        raise ArithmeticError(f"Unverified certificate: {a} != {b}")


def simplex(x):
    a = np.asarray(x, dtype=float)
    if np.any(a < 0.) or not np.isfinite(a).all() or abs(a.sum()-1.) > 5.e-13:
        raise ValueError("Invalid simplex")
    return a/a.sum()


def masses(y, t, w, events, scope):
    rows = []
    for flag in (y < t if scope == "low" else np.ones(len(y), dtype=bool), y >= t):
        a = np.where(flag, w, 0.)
        if scope == "events":
            ids = np.unique(events, return_inverse=True)[1]
            denom = np.bincount(ids, a)[ids]
            a[flag] /= denom[flag]
        if a.sum() <= 0. or not np.isfinite(a).all() or np.any(a < 0.):
            raise ValueError("Invalid population")
        rows.append(a/a.sum())
    return np.stack(rows, axis=1)


def read_vector(text, width):
    x = np.asarray(str(text).split(), dtype=float)
    if len(x) != width or not np.isfinite(x).all():
        raise ValueError("Invalid witness vector")
    return x


def bounds(line, blends, atoms, x, y, q, w, strata, offset, names):
    """Any row in [-1,1] supports absolute value, even at a sign tie."""
    labels = np.unique(strata)
    if (line.columns != " ".join(names) or sorted(blends.stratum) != list(labels)
            or set(atoms.stratum) != set(labels) or not set(atoms.population) <= {0, 1}):
        raise ValueError("Unexpected blend or witness arrangement")
    price = simplex([line.first_price, line.high_price])
    m = len(names)
    base = np.einsum("ij,i->j", w, abs(q-y))
    lower = -float(base@price)
    errors = -base
    for k in labels:
        take = strata == k
        z, u, v = x[take], w[take], y[take]
        a = np.ascontiguousarray((z-v[:, None]).T)
        limit = float(abs(a).max()) if offset else 0.
        row = blends.loc[blends.stratum == k].iloc[0]
        pred = np.einsum("ij,j->i", z, simplex(row[list(names)]))+row.intercept
        if not abs(row.intercept) <= limit:
            raise ValueError("Intercept outside the fitted range")
        errors += np.einsum("ij,i->j", u, abs(pred-v))
        gradient = np.zeros(m+1)
        for j in range(len(price)):
            cuts = atoms[(atoms.stratum == k) & (atoms.population == j)]
            if price[j] == 0.:
                if not cuts.empty:
                    raise ValueError("Unexpected zero-price support")
                continue
            for p, r in zip(simplex(cuts.mass), cuts.itertuples()):
                at = read_vector(r.theta, m+1)
                claimed = read_vector(r.support, m+1)
                # Match the sign convention and summation order for the point at
                # which the support was taken. Recompute the support independently.
                with np.errstate(all="ignore"):
                    sign = np.sign(at[:m]@a+at[m])
                s = sign*u[:, j]
                actual = np.r_[np.einsum("i,ji->j", s, a), s.sum()]
                same(actual, claimed)
                gradient += price[j]*p*actual
        lower += gradient[:m].min()-limit*abs(gradient[m])
    upper = errors.max()
    same(errors, [line.first, line.high])
    same([lower, upper], [line.lower, line.upper])
    if lower > upper+TOL:
        raise ArithmeticError("Inverted interval")
    status = "separated" if lower > 1.e-7 else "beaten" if upper < -1.e-7 else "inconclusive"
    if status != line.status or bool(line.resolved) != (line.upper-line.lower <= 2.e-6):
        raise ValueError("Invalid classification")
    return lower, upper


def replay(inputs, tag, scale, t, prefix, folder):
    def read(key):
        df = pd.read_csv(folder/(prefix+"_"+key+".csv"), float_precision="round_trip")
        if set(df.catalogue) != {tag} or set(df.scale) != {scale}:
            raise ValueError("Wrong panel")
        return df
    ledger, internal, blends, atoms = [read(key) for key in ("frontier", "internal", "blends", "certificate")]
    bank, target, y, fold, weight, event, _ = inputs
    rows = []
    ninternal, nblend, natom = 0, 0, 0
    for j, d in enumerate(DURATIONS):
        q = target[:, j]
        for scope in ("records", "low", "events"):
            w = masses(y, t, weight, event, scope)
            z = internal[(internal.seconds == d) & (internal.scope == scope)]
            if len(z) != 1:
                raise ValueError("Missing internal comparison")
            ninternal += 1
            raw = np.stack([bank[k][:, j] for k in TRIO])
            distance = np.maximum(0., np.maximum(raw.min(axis=0)-y, y-raw.max(axis=0)))
            same(np.einsum("ij,i->j", w, distance-abs(q-y)), z[["first", "high"]].values[0])
            for family, keys, separate, offset in menu(bank, scope):
                def select(df):
                    return df[(df.seconds == d) & (df.scope == scope) & (df.family == family)]
                lines, upper, lower = map(select, (ledger, blends, atoms))
                if len(lines) != 1:
                    raise ValueError("Missing frontier comparison")
                line = next(lines.itertuples())
                x = np.stack([bank[k][:, j] for k in keys], axis=1)
                lo, hi = bounds(line, upper, lower, x, y, q, w,
                                fold if separate else np.zeros_like(fold), offset, keys)
                nblend += len(upper)
                natom += len(lower)
                rows.append(dict(catalogue=tag, scale=scale, seconds=d, scope=scope, family=family,
                                 lower=lo, upper=hi, discrepancy=max(abs(lo-line.lower), abs(hi-line.upper)),
                                 supports=len(lower), blends=len(upper)))
    if (len(rows), ninternal, nblend, natom) != tuple(map(len, (ledger, internal, blends, atoms))):
        raise ValueError("Unexpected records")
    report = pd.DataFrame(rows)
    report.to_csv(folder/(prefix+"_replay.csv"), index=False, float_format="%.17g")
    print(scale, prefix, len(rows), natom, report.discrepancy.max(), flush=True)


def run(a):
    if a.scale in PERIODS:
        if a.tags or a.study is None:
            raise ValueError("Temporal study requires an upstream directory and no tags")
        for k in a.folds:
            for region in ("nc", "sc"):
                panel = transfer_data(a.root, a.results, a.study, a.scale, region, k)
                replay(panel, TAG, a.scale, 5., f"{region}_fold{k}", a.results/"oracles"/a.scale)
    else:
        for tag in a.tags or list(THRESHOLDS):
            panel = source_data(a.root, a.results, tag, a.scale)
            replay(panel, tag, a.scale, CUTOFF[tag], tag, a.results/"oracles"/a.scale)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--study", type=Path)
    p.add_argument("--scale", choices=("archive", "pilot", "full", *PERIODS), required=True)
    p.add_argument("--folds", type=int, nargs="+", choices=range(5), default=[0])
    p.add_argument("--tags", nargs="+", choices=[*THRESHOLDS, TAG])
    with threadpool_limits(1):
        run(p.parse_args())
