"""P262. Compare the sign sweep and radius search against exhaustive small problems."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.transport_descent import Block, Directions, Program, MARGIN, critical
from experiments.transport_fit import Design, Risk


def all_planes(b, radius, high=False, separate=False):
    """Direct Cartesian product including every optional subset and tie assignment."""
    event = np.arange(len(b.w)) if separate else b.event
    choices = []
    for e in np.unique(event):
        use = event == e
        mid = b.y[use][0]
        l, u = mid-radius, mid+radius
        options = set()
        if high:
            if l < b.t:
                options.add((0., (0.,)*b.x.shape[1]))
            l = max(l, b.t)
        if l <= u:
            p, w, x = b.pool[use], b.w[use], b.x[use]
            for label in set([l, u]+list(p[(p >= l) & (p <= u)])):
                signs = [[1., -1.] if v == label else [np.sign(v-label)] for v in p]
                for choice in product(*signs):
                    vec = np.sum(x*(w*choice)[:, None], axis=0)
                    options.add((w.sum(), tuple(vec)))
        choices.append(list(options))
    planes = []
    for scenario in product(*choices):
        weights, payoffs = zip(*scenario, strict=True)
        if sum(weights):
            planes.append(np.sum(payoffs, axis=0)/sum(weights))
    return np.unique(planes, axis=0)


def brute(b, spec, radius, separate=False):
    """Dense LP using every catalogue and every active residual sign."""
    a, h = (all_planes(b, radius, k, separate) for k in (False, True))
    g, bounds = spec.domain()
    rows = np.column_stack((np.vstack((g, a, h)), np.r_[np.zeros(len(g)+len(a)), -np.ones(len(h))]))
    sol = linprog(np.r_[np.zeros(spec.dim), 1.], rows, np.r_[np.ones(len(g)), np.zeros(len(a)+len(h))],
                  bounds=bounds+[(None, None)], method="highs",
                  options={"primal_feasibility_tolerance":1.e-9, "dual_feasibility_tolerance":1.e-9})
    if not sol.success:
        raise ArithmeticError(sol.message)
    return -sol.fun, a, h


def example(rng, k):
    n = int(rng.integers(1, 5))
    event = np.r_[np.arange(n), rng.integers(n, size=rng.integers(0, 4))]
    rng.shuffle(event)
    m = len(event)
    centers = rng.integers(-3, 4, size=n)/4.
    centers[0] = [0., .25, .5, .75][k % 4]
    spec = [Design(("mix",), False, False), Design((), False),
            Design(("ordinary", "prior"), False), Design(("mix", "high"))][k//4 % 4]
    b = Block(rng.integers(-4, 5, size=m)/4.,
              rng.integers(-5, 6, size=(m, spec.dim))/4.,
              centers[event], event, rng.integers(1, 7, size=m).astype(float), 0.)
    return b, spec


def check(rng, k, separate):
    b, spec = example(rng, k)
    beta = rng.integers(-3, 4, size=spec.dim)/4.
    # Denominators are powers of two. Every nonzero clearance between a
    # forecast and one of the queried endpoints or knots is at least 1/8.
    step = 2.**-12
    knots = sorted({0.} | set(abs(b.pool-b.y)) | set(abs(b.y-b.t)))
    queries = sorted(knots+[(l+u)/2 for l, u in zip(knots[:-1], knots[1:], strict=True)])
    feasible, worst = [], np.zeros(6)
    for j, radius in enumerate(queries):
        opt, a, h = brute(b, spec, radius, separate)
        d = Directions([b], knots[j//2], right=bool(j%2), separate=separate)
        ans = Program(d, spec).solve()
        feasible.append(opt > MARGIN)
        slope = d.evaluate(beta).values
        direct = np.asarray([np.max(np.sum(planes*beta, axis=1)) for planes in (a, h)])
        finite = Risk(b.pool, b.x, b.y, b.event, b.w, b.t, radius,
                      "separate" if separate else "shared")
        step_value = finite.evaluate(step*beta).values/step
        predicted = np.array([ans.all_slope, -ans.gain])
        step_opt = finite.evaluate(step*ans.direction).values/step
        worst = np.maximum(worst, [abs(ans.gain-opt), abs(ans.upper-opt),
                           abs(slope-direct).max(), abs(slope-step_value).max(),
                           abs(predicted-step_opt).max(), ans.all_slope])
    index = feasible.index(False)
    answer = critical(b, spec, separate=separate)
    if (not answer["exact_index"] or answer["index"] != index or any(feasible[index:])
            or answer["right"] != knots[index//2] or answer["right_open"] != bool(index%2)
            or np.max(worst[:2]) > MARGIN+1.e-8 or np.max(worst[2:]) > 1.e-9):
        raise ArithmeticError((k, separate, answer, index, worst, feasible))
    return dict(problem=k, separate=separate, rows=len(b.y), queries=len(queries), index=index,
                radius=answer["right"], open=answer["right_open"], iterations=answer["tests"],
                error=worst[0], dual=worst[1], sweep=worst[2], step=worst[3],
                step_opt=worst[4], violation=worst[5])


def main(dest=Path("results/transport_descent")):
    rows = []
    for separate in (False, True):
        rng = np.random.default_rng(262)
        for k in range(256):
            rows.append(check(rng, k, separate))
    df = pd.DataFrame(rows)
    dest.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest/"checks.csv", index=False, float_format="%.17g")
    print(df.groupby("separate").queries.sum())
    print(df.loc[:, "error":].max())


if __name__ == "__main__":
    main()
