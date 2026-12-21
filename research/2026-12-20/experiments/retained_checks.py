"""P121. Direct record LPs, dual-pair checks and lexicographic response paths."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from experiments.retained import Design
from experiments.robust_pairs import optimize


def direct(panel, floor=0., gain=None, lex=False):
    """One variable per grid point, observation error and common retention level."""
    x, t, w = panel.x, panel.t, panel.w
    n, m = len(x), len(t)
    eye = np.eye(n+m+1)
    cost = np.r_[np.zeros(n), w, 0.]
    rows, rhs = [], []
    for i in range(n):
        rows.append(x[i]*eye[-1]-eye[i])
        rhs.append(0.)
        if i:
            rows.extend([eye[i]-eye[i-1], eye[i-1]-eye[i]])
            rhs.extend([x[i]-x[i-1], 0.])
    for i, (a, b) in enumerate(zip(panel.left, panel.right)):
        rows.extend([-eye[a]-eye[n+i], eye[b]-eye[n+i]])
        rhs.extend([-t[i], t[i]])
    bounds = [(0., z) for z in x]+[(0., None)]*m
    ref = float(np.sum(w*abs(t)))
    if gain is None:
        bounds.append((floor, floor))
    else:
        rows.append(cost+gain*eye[-1])
        rhs.append(ref)
        bounds.append((0., 1.))
    equal, value = [], []

    def solve(obj):
        fit = linprog(obj, rows, rhs, A_eq=equal or None, b_eq=value or None,
                      bounds=bounds, method="highs-ds", options=dict(
                          primal_feasibility_tolerance=1.e-9, dual_feasibility_tolerance=1.e-9))
        if not fit.success:
            raise ArithmeticError(fit.message)
        return fit

    if gain is not None:
        return -solve(-eye[-1]).fun
    result = solve(cost)
    best = result.fun
    if lex:
        equal.append(cost)
        value.append(best)
        for j in range(1, n):
            result = solve(eye[j])
            equal.append(eye[j])
            value.append(result.fun)
    return best-ref, result.x[:n]


def pairing(panel, floor):
    x, t, w = panel.x, panel.t, panel.w
    lo, hi = np.r_[x[panel.left], x], np.r_[x[panel.right], x]
    d = np.maximum(0., lo[:, None]-hi[None, :])
    # Empty-weight guard rows at every knot enforce the lower obstacle.
    y = np.r_[t, np.zeros_like(x)]
    a = np.r_[w, np.zeros_like(x)]
    l = np.r_[np.zeros_like(t), floor*x]
    u = np.r_[np.full_like(t, x[-1]), x]
    return optimize(d, y, a[None], [np.sum(w*abs(t))], (l, u)).value


def example(seed, anchored=False):
    r = np.random.default_rng(81889+seed)
    size, n = int(r.integers(3, 8)), int(r.integers(5, 18))
    x = np.arange(size)/4.
    left = r.integers(size, size=n)
    right = np.minimum(left+r.integers(0, 3, n), size-1)
    if anchored:
        left = np.where(left == right, left, 0)
    t = r.integers(-1, size+2, n)/4.
    weight = r.integers(1, 8, n)
    return Design(x, x[left], x[right], t, weight)


def check(seed):
    panel = example(seed)
    s = (seed % 11)/10.
    a, b, _, _ = panel.minimum(s)
    v, _ = direct(panel, s)
    pair = pairing(panel, s)
    gain = -direct(panel)[0]
    answer = panel.fit()
    early = example(seed).fit(limit=1)
    gap = max(abs(v-a), abs(v-b), abs(pair-v), abs(gain-answer.gain_low),
              abs(gain-answer.gain_high))
    if gap > 2.e-7:
        raise AssertionError("Mismatched projected loss")
    if gain > 1.e-9:
        best = direct(panel, gain=gain)
        for fit in (answer, early):
            if (best < fit.fraction_low-1.e-7 or best > fit.fraction_high+1.e-7 or
                    panel.risk(fit.balanced.y)+gain*fit.fraction_low > 2.e-7 or
                    np.min(fit.balanced.y-fit.fraction_low*panel.x) < -1.e-9):
                raise AssertionError("Balanced objective outside the bracket")
        if answer.fraction_high-answer.fraction_low > 2.1e-5:
            raise AssertionError("Unresolved full fit")
    else:
        best = np.nan
        if not answer.degenerate:
            raise AssertionError("Expected a zero gain")
    return dict(seed=seed, direct=v, pair=pair, lower=a, upper=b, accuracy=gain,
                gap=gap, optimum=best, achieved=answer.fraction_low,
                allowed=answer.fraction_high, early_low=early.fraction_low,
                early_high=early.fraction_high, degenerate=answer.degenerate)


def path(seed, anchored):
    panel = example(seed, anchored)
    x = panel.x
    slopes = np.r_[-x, x]
    old = None
    for f in (0., .121237, .337127, .463239, .706827, .836013, 1.):
        _, curve = direct(panel, f, lex=True)
        if old is not None:
            a0, prev = old
            if np.max(abs(curve-prev)) > (f-a0)*x[-1]+2.e-8:
                raise AssertionError("Excessive path sensitivity")
            if anchored and np.any(curve < prev-1.e-8):
                raise AssertionError("Anchored paths must be nested")
        old = f, curve
        if 0. < f < 1.:
            h = 1.e-6
            _, near = direct(panel, f+h, lex=True)
            rate = (near-curve)/h
            diff = abs(rate[:, None]-slopes[None, :]).min(axis=1).max()
            if diff > 2.e-6:
                raise AssertionError("Unexpected active slope or a kink in the test window")
            yield dict(seed=seed, anchored=anchored, fraction=f, dimension=len(x), slope_error=diff,
                       negative=(rate < -1.e-6).sum(), positive=(rate > 1.e-6).sum(),
                       lipschitz=np.max(abs(rate))/x[-1])


def reversal():
    # Any interval [p,q] with p>0 can produce this reversal.
    for p, q in ((.1, .2), (.25, .6), (.7, .8), (1., 2.), (.03, .04)):
        t = .7*p
        h = .5*min((q-p)/2., t*(q-p)/(p+q))
        panel = Design([0., p, q], [p, p], [q, p], [t, 0.], [2., 1.])
        for s, expected in ((t/q, [t, t]), ((t+h)/q, [t-h, t+h])):
            _, v = direct(panel, s, lex=True)
            np.testing.assert_allclose(v[1:], expected, atol=2.e-9)
            np.testing.assert_allclose(panel.minimum(s)[2].y, v, atol=2.e-9)
            yield dict(p=p, q=q, target=t, step=h, floor=s, left=v[1], right=v[2])


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        cases = (check(i) for i in range(240))
        paths = (row for i in range(72) for flag in (False, True) for row in path(i, flag))
        for key, rows in [("reversal", reversal()), ("bounds", cases), ("paths", paths)]:
            table = pd.DataFrame(rows)
            table.to_csv(folder/(key+".csv"), index=False)
            print(key, len(table), flush=True)


if __name__ == "__main__":
    run(Path("results/retained_checks"))
