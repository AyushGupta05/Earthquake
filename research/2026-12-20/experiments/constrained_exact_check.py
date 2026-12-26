"""Recheck the fixed 135 baseline examples independently of LP feasibility tolerances."""
from fractions import Fraction as F
from math import nextafter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import constrained_exact as exact, constrained_baseline as baseline
from experiments import constrained_regret as cr
from experiments.constrained_checks import DEST, BUDGETS, PREVALENCE


def lower_display(bound):
    """Both the binary64 value and its 17-digit text must be conservative."""
    if bound < 0:
        raise ValueError("Expected a nonnegative guarantee")
    x = float(bound)
    while F(x) > bound or F("%.17g" % x) > bound:
        x = nextafter(x, 0.)
    return x


def convert(q):
    """Interpret binary64 data exactly and assign the rounding residual to the largest mass."""
    def row(values):
        vals = [F(float(a)) for a in values]
        j = int(np.argmax(values))
        if abs(1-sum(vals)) > F(1, 10**14):
            raise ValueError("Probability imbalance larger than roundoff")
        vals[j] += 1-sum(vals)
        return vals
    return exact.Table(row(q.x), [F(float(y)) for y in q.y], [row(v) for v in q.p])


def divergence(p, q):
    if p.x != q.x or p.y != q.y:
        raise ValueError("Use the same support and design")
    y = q.y
    def weighted(row):
        total = sum(u*(1+3*(v >= 0)) for u, v in zip(row, y))
        return total, sum(u*(1+3*(v >= 0))*abs(v) for u, v in zip(row, y))/total
    value = F(0)
    for w, left, right in zip(q.x, p.p, q.p):
        diff = F(0)
        for i in range(len(y)-1):
            diff += left[i]-right[i]
            value += w*(y[i+1]-y[i])*diff**2
        d, a = weighted(left)
        value += w*d*(a-weighted(right)[1])**2
    return value


def check(p, z, name, w, beta, kappa, _difference):
    q, b = convert(w.forecast), tuple(F(float(v)) for v in w.b)
    # Allow only the stated outward rounding of the supplied prevalence interval.
    eps = F(1, 10**14)
    upper = F(p*(1+kappa))+eps
    cost = F(str(z))
    result = exact.certify(q, b, cost, upper)
    proposal, fallback = cr.tightened(w.forecast, w.b, z, "distance")
    old_action, old = baseline.certify(w.forecast, w.b, p*(1+kappa), z)
    if fallback != (result.proposal is None):
        raise ArithmeticError("Feasibility mismatch")
    gap = None
    if not fallback:
        high = float(w.forecast.costs(proposal)[1].sum())
        gap = abs(high-float(result.proposal.high))
        if not np.isfinite(gap) or gap > 1.e-9:
            raise ArithmeticError("Different forecast objectives")
    changed = (old > 0) != (result.lower > 0)
    tied = False
    if changed and not fallback:
        prior_action = tuple(F(float(v)) for v in proposal)
        trial = exact.Optimum(prior_action, *q.risks(prior_action), result.proposal.price)
        tau = exact.root_upper(exact.root_upper(cost))
        radii = [min(F(1), 2*tau) if m <= tau else F(1) for _, m in q.moments()]
        exact.validate(q, result.cap, radii, trial)
        smooth, jump = exact._penalty(q, b, prior_action, cost)
        exact_positive = q.risks(b)[1]-trial.high > smooth+jump
        tied = (trial.high == result.proposal.high and prior_action != result.proposal.action
                and exact_positive == (old > 0))
        if old > 0:
            np.testing.assert_array_equal(old_action, proposal)
    if changed and not tied:
        raise ArithmeticError("Unexplained sign change")
    slack, margins, budgets = [], [], []
    for law in w.truth:
        world = convert(law)
        rate = sum(x*s for x, (s, _) in zip(world.x, world.moments()))
        if not F(p)-eps <= rate <= upper or not rate > 0:
            raise ArithmeticError("Invalid prevalence")
        base, prior = world.risks(b)
        actual, new = world.risks(result.issued)
        slack.append(base-actual)
        margins.append((prior-new)/rate-result.lower)
        budgets.append(cost-divergence(world, q))
    if min(slack+margins+budgets) < 0:
        raise ArithmeticError("Exact inequality failed")
    return dict(example=name, p=p, z=z, beta=beta, kappa=kappa, fallback=fallback,
                guaranteed=lower_display(result.lower), guaranteed_exact=str(result.lower),
                lp_bound=old, sign_changed=changed, exact_tie=tied,
                min_ordinary_saving=float(min(slack)),
                min_high_reserve=float(min(margins)), min_score_reserve=float(min(budgets)),
                objective_error=gap)


def run():
    rows = [check(p, z, *row) for p in PREVALENCE for z in BUDGETS for row in baseline.cases(p, z)]
    frame = pd.DataFrame(rows)
    if len(frame) != 135 or frame.duplicated(["example", "p", "z", "beta", "kappa"]).any():
        raise ArithmeticError("Incomplete ledger")
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST/"exact.csv"
    frame.to_csv(path, index=False, float_format="%.17g")
    saved = pd.read_csv(path, dtype=str)
    for row, original in zip(saved.itertuples(), rows, strict=True):
        bound = F(row.guaranteed_exact)
        if (row.guaranteed_exact != original["guaranteed_exact"] or F(row.guaranteed) > bound
                or F(float(row.guaranteed)) > bound):
            raise ArithmeticError("Invalid serialized lower bound")
    print(frame.groupby("example").agg(cases=("z", "size"), infeasible=("fallback", "sum"),
          positive=("guaranteed", lambda v:(v > 0).sum()), ties_checked=("exact_tie", "sum"),
          lp_error=("objective_error", "max")))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
