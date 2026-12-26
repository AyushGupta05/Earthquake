"""P107. Compare greedy optima to LPs and integrate the gain curve from its breakpoints."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.rank_curve import Curve, fit, ideals


def lp(g, lengths, costs, mass, order, level):
    """An independent transport formulation with one variable per allowed transfer."""
    n = len(mass)
    reach = np.eye(n, dtype=bool)
    for i, j in order:
        reach[i, j] = True
    for _ in range(n):
        reach |= reach @ reach
    # From the initial allocation at group j to any segment in group i preceding j.
    piece, origin = np.where(reach[g])
    nvar = len(piece)
    eq = np.zeros((n, nvar))
    cap = np.zeros((len(g), nvar))
    eq[origin, np.arange(nvar)] = 1.
    cap[piece, np.arange(nvar)] = 1.
    answer = linprog(costs[piece], A_ub=cap, b_ub=lengths,
                     A_eq=eq, b_eq=level*mass, method="highs")
    if not answer.success:
        raise ArithmeticError(answer.message)
    return answer.fun


def breakpoints(curve):
    """Possible changes to the minimum of the ideal bounds, including after each piece."""
    mask = (np.tri(curve.n+1, curve.n, -1) if curve.mask is None else curve.mask.astype(float))
    weight = np.sum(mask*curve.mass, axis=1)
    diff = weight[:, None]-weight[None, :]
    support = np.zeros(len(mask))
    levels = [0., 1.]
    for i, length in zip(curve.g, curve.length):
        support += length*mask[:, i]
        nums = support[:, None]-support[None, :]
        ok = (diff > 1.e-10) & (nums >= 0.) & (nums <= diff)
        levels.extend(nums[ok]/diff[ok])
    return np.unique(levels)


def audit(seed, count):
    rng = np.random.default_rng(seed)
    for rep in range(count):
        n = rng.integers(2, 7).item()
        chain = rep % 2 == 0
        edges = [(j-1, j) for j in range(1, n)] if chain else [
            (i, j) for i, j in combinations(range(n), 2) if rng.random() < .38]
        groups = np.r_[np.arange(n), rng.integers(0, n, n+3)]
        m = rng.integers(1, 12, len(groups))/8.
        cost = rng.integers(-8, 9, len(groups))/8.
        model = Curve(groups, m, cost, None if chain else edges)
        points = np.sort(np.r_[0., rng.random(4), 1.])
        result = model.solve(points)
        ranks = ideals(n, edges)
        delta = (result.fraction-points[:, None])*model.mass
        constraints = np.einsum('ij,kj->ik', delta, ranks)
        # A new nondecreasing transformation of the ordered marginal costs.
        index = np.unique(cost, return_inverse=True)[1]
        alt = np.cumsum(rng.integers(0, 4, index.max()+1))[index]
        warped = Curve(groups, m, alt, None if chain else edges)
        gap, transformed = 0., 0.
        for j, level in enumerate(points[1:-1], 1):
            plain = lp(groups, m, cost, model.mass, edges, level)
            changed = lp(groups, m, alt, model.mass, edges, level)
            gap = max(gap, abs(result.loss[j]-plain))
            value = warped.charges(result.fraction[j:j+1]*model.mass)[0]
            transformed = max(transformed, abs(value-changed))
        max_area = None
        if chain:
            z, f, projection, area = model.projection()
            knots = breakpoints(model)
            solution = model.solve(knots)
            gains = solution.flat-solution.loss
            integral = np.sum(.5*(gains[1:]+gains[:-1])*np.diff(knots))
            # Recover each cost directly from the fitted distributions.
            cdf = np.minimum(points[:, None, None], projection[None])
            quantile = np.sum(np.diff(cdf, axis=1, prepend=0.)*model.mass, axis=-1)
            estimated = np.sum(quantile*z, axis=1)
            max_area = max(abs(integral-area), np.max(abs(estimated-result.loss)))
            np.testing.assert_allclose(f[-1], np.ones(n), atol=1.e-10)
        if (min(constraints.ravel()) < -1.e-9 or gap > 1.e-9 or transformed > 1.e-9
                or (chain and max_area > 1.e-9)):
            raise ArithmeticError("P107 numerical check failed")
        yield dict(case=rep, chain=chain, groups=n, ideals=len(ranks),
                   lp_gap=gap, warped_gap=transformed, area_or_curve=max_area,
                   max_transfer=float(np.max(abs(result.fraction-points[:, None]))))


def observations(seed, count):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        n = rng.integers(2, 20).item()
        groups = np.r_[np.arange(n), rng.integers(0, n, n*10)]
        w = rng.uniform(.01, 2., len(groups))
        y = rng.uniform(-1., 8., len(groups))
        r = rng.uniform(0., 4., len(groups))
        u = r+rng.uniform(.01, 1., len(groups))
        m = fit(r, u, y, w, groups)
        a = np.linspace(0., 1., 31)
        z = m.solve(a)
        change = abs(r+(u-r)*z.fraction[:, groups]-y)-abs(r-y)
        np.testing.assert_allclose(np.sum(change*w, axis=1), z.loss, rtol=0., atol=1.e-10)
        p = rng.uniform(0., 1., n)
        phat = np.sort(p)[::-1]
        for target in (p, phat):
            excess = np.sum((z.fraction-a[:, None])*m.mass*target, axis=1)
            bound = np.sqrt(np.sum(m.mass*(target-phat)**2)*m.total*a*(1.-a))
            if np.min(excess+bound) < -1.e-10:
                raise ArithmeticError("Invalid bound on probability error")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/rank_curve_checks.csv"))
    args = parser.parse_args()
    table = pd.DataFrame(audit(10741, 240))
    observations(10742, 1000)
    print(table.groupby("chain").max())
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.dest, index=False, float_format="%.16g")
