"""Numerically check the proposed minimax witnesses against independent linear programs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import constrained_examples as ex, constrained_regret as cr


DEST = Path("results/constrained")
TOL = 2.e-8
PREVALENCE = (1./8, 1./32, 1./256)
BUDGETS = (1.e-4, 1.e-6, 1.e-8, 1.e-10, 1.e-12)
MARGINS = (None, (4., 1.), (2., .5), (64., 1.))


def check(w, pi, mode, margin=None, factor=7., budget=None):
    q, laws, b = w.forecast, w.truth, w.b
    for p in (*laws, q):
        np.testing.assert_allclose(p.prevalence(), pi, atol=1.e-14, rtol=0.)
        if margin is not None and p.margin(margin[1]) > margin[0]+1.e-10:
            raise ArithmeticError("Margin assumption is violated")
    ds, source = [], []
    for p in laws:
        div = cr.divergence(p, q)
        np.testing.assert_allclose(list(div.values())[:3], cr.objective(p, q),
                                   atol=2.e-14, rtol=0.)
        ds.append(div[mode])
        source.append(cr.divergence(p.augment(factor), q.augment(factor))[mode])
    np.testing.assert_allclose(ds, factor*np.array(source), atol=1.e-15, rtol=1.e-12)
    z = max(ds) if budget is None else budget
    if z < 0. or max(ds) > z*(1.+1.e-9)+1.e-17:
        raise ArithmeticError("Score budget exceeded")
    report, opt, val = cr.minimax(laws, b)
    target_error = float(np.max(np.abs(opt-w.target)))
    worst_error = float(abs(val-w.regret))
    if max(target_error, worst_error) > TOL:
        raise ArithmeticError(f"LP versus predictions: {opt} vs {w.target}, {val} vs {w.regret}")
    issued, fallback = cr.tightened(q, b, z, mode, margin)
    gaps, costs, high = [], [], []
    for i, p in enumerate(laws):
        baseline, large = p.risk(b)
        a, h = p.risk(issued)
        gaps.append(p.slack(b))
        costs.append(a-baseline)
        high.append(h-opt[i])
        if (p.risk(report)[0] > baseline+TOL or a > baseline+TOL or
                h < opt[i]-TOL or p.risk(report)[1] > opt[i]+val+TOL):
            raise ArithmeticError("Optimization or ordinary constraint violated")
    return dict(score=mode, pi=pi, C=margin[0] if margin else np.nan,
                alpha=margin[1] if margin else np.nan, factor=factor,
                deployment=max(ds), source=max(source), z=z, g_min=min(gaps),
                exact=w.regret, lp=val, optimum_error=target_error, lp_error=worst_error,
                fallback=fallback, ordinary_max=max(costs), worst_regret=max(high))


def sweep():
    records = []
    for pi in PREVALENCE:
        for z in BUDGETS:
            for margin in MARGINS:
                for mode in cr.SCORES:
                    w = ex.rare(pi, z, mode) if margin is None else ex.interior(pi, z, mode, margin)
                    lower = check(w, pi, mode, margin, budget=z)
                    norm = min(1., ex.rate(pi, z, mode, margin))
                    if lower["g_min"] < .25-1.e-10 or w.regret < norm/500.:
                        raise ArithmeticError("Weak or ineligible rare-target example")
                    records.append(dict(term="prevalence", rate=norm, **lower))
            for g in (1./16, 1./128, 1./1024):
                for margin in (None, (4., 1.)):
                    w = ex.nearly_optimal(pi, z, g, margin is not None)
                    norm = min(1., np.sqrt(z)/g)
                    for mode in cr.SCORES:
                        lower = check(w, pi, mode, margin, budget=z)
                        if abs(lower["g_min"]-g) > TOL or w.regret < norm/20.:
                            raise ArithmeticError("Weak or ineligible small-slack example")
                        records.append(dict(term="slack", rate=norm, **lower))
    return pd.DataFrame(records)


def limits():
    rows = []
    for pi in PREVALENCE:
        for epsilon in (1.e-2, 1.e-3, 1.e-4, 1.e-5, 1.e-6):
            for margin in (None, (4., 1.)):
                w = ex.zero(pi, epsilon, margin is not None)
                for mode in cr.SCORES:
                    out = check(w, pi, mode, margin)
                    if abs(out["g_min"]) > TOL:
                        raise ArithmeticError("Baseline is not optimal")
                    rows.append(dict(term="zero", epsilon=epsilon, **out))
            w = ex.improvement(pi, epsilon)
            for mode in ("crps", "distance", "brier", "kl"):
                out = check(w, pi, mode)
                first, second = [p.risk(w.b)[1]-v for p, v in zip(w.truth, w.target, strict=True)]
                np.testing.assert_allclose([first, second], [1., 0.])
                rows.append(dict(term="gain", epsilon=epsilon, gain_first=first, gain_second=second, **out))
    return pd.DataFrame(rows)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for key, frame in (("bounds", sweep()), ("limits", limits())):
        frame.to_csv(DEST/(key+".csv"), index=False, float_format="%.17g")
        cols = ["optimum_error", "lp_error", "ordinary_max"]
        print(key, len(frame), frame.groupby("term")[cols].max().to_string(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
