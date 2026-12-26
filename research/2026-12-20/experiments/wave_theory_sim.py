"""Prespecified simulations of one-view prediction and unknown correspondence."""
from __future__ import annotations

from math import sqrt

import numpy as np

from experiments import wave_theory as pop
from experiments.wave_theory_design import LAWS, grouping_rates

SEED = 261226
MU = .35
PV = .01
BATCHES = (1, 2, 4, 8, 16)
N_GROUP = 200_000
N_TEST = 1_000_000


def moments(x):
    return float(np.mean(x)), float(np.std(x, ddof=1)/sqrt(len(x)))


def check(estimate, se, value):
    if not (se >= 0. and abs(estimate-value) <= 6.*se+1.e-5):
        raise ArithmeticError(f"Simulation discrepancy {estimate} vs {value} at SE {se}")


def single_view(known_z, mixed_z):
    """Generate complete observations independently for the two label intervals."""
    ref_z = pop.log_odds(PV)
    law = LAWS["removable"]
    expected = dict(reference=pop.REFERENCE, correct=pop.known(known_z, MU),
                    reversed=pop.known(known_z, MU, reversed_sign=True),
                    symmetric=pop.symmetric(mixed_z, MU))
    values = {}
    for high, label in enumerate(("common", "high")):
        rng = np.random.default_rng([SEED, 100+high])
        losses = {k: np.empty(N_TEST) for k in expected}
        for i in range(0, N_TEST, 10_000):
            n = min(10_000, N_TEST-i)
            d = 2*rng.integers(0, 2, n)-1
            y = (high-1)*pop.WIDTH + high + rng.uniform(0., pop.WIDTH, n)
            b, u, v, e = rng.standard_normal((4, n))
            b += high*pop.BASE
            a = d*(high*MU + u*sqrt(law.tau2)) + v*sqrt(law.nu2) + e*sqrt(law.sigma2)
            cue = d*a
            old = pop.BASE*b-pop.BASE**2/2.
            new = old-MU**2/2.
            odds = dict(reference=old+ref_z, correct=known_z+new+MU*cue,
                        reversed=known_z+new-MU*cue,
                        symmetric=mixed_z+new+pop.log_cosh(MU*cue))
            for rule, z in odds.items():
                losses[rule][i:i+n] = np.abs(y-pop.median(z))
        for name, vec in losses.items():
            truth = getattr(expected[name], label)
            base = getattr(expected["reference"], label)
            mc, se = moments(vec)
            change, se_change = moments(vec-losses["reference"])
            check(mc, se, truth)
            check(change, se_change, truth-base)
            values[name, label] = dict(metric=label, rule=name, exact=truth,
                                       estimate=mc, se=se, delta_exact=truth-base,
                                       delta_estimate=change, delta_se=se_change)
    for name, law_risk in expected.items():
        a, b = (values[name, s] for s in ("common", "high"))
        row = dict(metric="overall", rule=name)
        for key in ("exact", "estimate", "delta_exact", "delta_estimate"):
            row[key] = (1.-PV)*a[key]+PV*b[key]
        for key in ("se", "delta_se"):
            row[key] = float(np.hypot((1.-PV)*a[key], PV*b[key]))
        check(row["estimate"], row["se"], law_risk.overall(PV))
        check(row["delta_estimate"], row["delta_se"], row["delta_exact"])
        values[name, "overall"] = row
    return list(values.values())


def grouped_data(law, balanced, n, rng):
    """Draw two new rare events. Return X=dA, the true and a random partner."""
    up, vp, uq, vq = rng.standard_normal((4, n))
    xp, xq, yq, yp = rng.standard_normal((4, n))*sqrt(law.sigma2) + MU
    xp += up*sqrt(law.tau2) + vp*sqrt(law.nu2)
    yp += up*sqrt(law.tau2) - vp*sqrt(law.nu2)
    xq += uq*sqrt(law.tau2) + vq*sqrt(law.nu2)
    yq += uq*sqrt(law.tau2) + (-1 if balanced else 1)*vq*sqrt(law.nu2)
    rows = np.arange(n)
    choices = 2 if balanced else 3
    true, shuffled = rng.integers(0, choices, (2, n))
    x = np.array([xp, xq, yq, yp])
    # Move the positive partner of the final negative row into its random slot.
    x[0] = x[true, rows]
    x[true, rows] = xp
    return x, true, shuffled


def group_scores(law, balanced, x, true, shuffled):
    """Scores for one batch. Only their signs after summing across batches matter."""
    r = law.tau2-law.nu2
    common = law.tau2+law.nu2
    pooled = x.sum(axis=0)
    if balanced:
        oracle = pooled/(1.+r)
        return dict(oracle=oracle, hidden=2.*MU*oracle, pooled=pooled,
                    centered=pooled, shuffled_centered=pooled)

    def quad(a, b, corr):
        return (a*a+b*b-2.*corr*a*b)/(1.-corr**2)

    scores, q = [], []
    for j in range(3):
        first, last = x[j], x[3]
        mid, other = x[(j+1) % 3], x[(j+2) % 3]
        scores.append((first+last)/(1.+r)+(mid+other)/(1.+common))
        q.append(quad(first, last, r) + quad(mid, other, common))
    scores, q = np.array(scores), np.array(q)
    # The determinant and squared mean term are equal for every permutation.
    llr = (np.logaddexp.reduce(-q/2. + MU*scores, axis=0)
           - np.logaddexp.reduce(-q/2. - MU*scores, axis=0))
    i = np.arange(len(pooled))
    return dict(oracle=scores[true, i], hidden=llr, pooled=pooled,
                centered=x[true, i]+x[3], shuffled_centered=x[shuffled, i]+x[3])


def correspondence(label, law, balanced, known_z):
    """Simulate nested numbers of independent batches under a positive orientation."""
    modes = ("oracle", "hidden", "pooled", "centered", "shuffled_centered")
    rng = np.random.default_rng([SEED, 200+2*list(LAWS).index(label)+int(balanced)])
    # Paired trials share the true matching, raw noises and feature orientations.
    errors = {b: {} for b in BATCHES}
    for start in range(0, N_GROUP, 20_000):
        n = min(20_000, N_GROUP-start)
        scores = {name: np.zeros(n) for name in modes}
        for j in range(1, max(BATCHES)+1):
            item = group_scores(law, balanced, *grouped_data(law, balanced, n, rng))
            for name in modes:
                scores[name] += item[name]
            if j not in BATCHES:
                continue
            margin = np.abs(np.tanh(MU*scores["oracle"]))
            wrong = scores["oracle"] < 0.
            for name in modes:
                pred = scores[name] < 0.
                # |2P(theta=+|X,matching)−1| times disagreement is the
                # conditional extra risk. It is even under sign reversal.
                extra = margin*(pred != wrong)
                errors[j].setdefault(name, []).append((pred, extra))

    good = pop.known(known_z, MU)
    bad = pop.known(known_z, MU, reversed_sign=True)
    if good.high >= bad.high or good.common != bad.common:
        raise ArithmeticError("Unexpected risk ordering")
    rows = []
    for j, trials in errors.items():
        exact = grouping_rates(law, MU, j, balanced)
        if balanced:
            exact["hidden"] = exact["oracle"]
        for name in modes:
            indicator, extra = (np.concatenate(parts) for parts in zip(*trials[name], strict=True))
            mc, se = moments(indicator)
            excess, excess_se = moments(extra)
            err = exact["oracle"]+excess
            # Indicator and posterior-gap estimates share trials. Check their
            # difference with the empirical standard error of the paired difference.
            diff, diff_se = moments(indicator-extra)
            check(diff, diff_se, exact["oracle"])
            if name in exact:
                check(mc, se, exact[name])
                check(err, excess_se, exact[name])
                err = exact[name]
            high_risk = good.high + err*(bad.high-good.high)
            overall = (1.-PV)*good.common + PV*high_risk
            rows.append(dict(law=label, layout="balanced" if balanced else "mixed",
                             rare_events=2*j, records=4*j, method=name, raw_error=mc,
                             raw_se=se, paired_excess=excess, paired_se=excess_se,
                             sign_error=err, exact=int(name in exact),
                             mean_mae=overall, mean_high=high_risk))
    return rows
