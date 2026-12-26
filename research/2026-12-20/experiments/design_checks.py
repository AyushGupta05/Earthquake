"""Independent optimization and physical checks of P225 and P226."""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.price_design import Coordinates, cost_rows, design, equally_spaced


def prices(rng, c, k, mode):
    # Adjacent price ratios increase weakly. Ties are exact before normalization.
    t = np.linspace(-1., 1., k) if mode != "tie" else np.arange(k)//2/max(k//2, 1)
    slopes = np.sort(rng.uniform(-1.6, 1.6, c))
    lam = rng.uniform(.5, 2., k)*np.exp(slopes[:, None]*t)
    if mode == "zero":
        for j in range(c):
            lo = (j*(k-1))//(2*(c-1))
            hi = k-((c-1-j)*(k-1))//(2*(c-1))
            lam[j, :lo] = 0.
            lam[j, hi:] = 0.
    if mode == "separate":
        for j in range(c):
            lam[j, np.arange(k)*c//k != j] = 0.
    return lam/lam.sum(axis=1, keepdims=True)


def independent_action_lp(w, classes, u):
    """Original variables are the probabilities over grid actions at every price."""
    actions = len(classes)+1
    depth = w.shape[1]
    cdf = np.arange(actions)[None, :] <= np.arange(actions-1)[:, None]
    total = np.kron(np.eye(depth), np.ones((1, actions)))
    match = np.einsum("si,sa->sia", w[classes], cdf).reshape(actions-1, -1)
    # Every off-diagonal error with unit weight at every threshold.
    sign = np.sign(np.arange(len(w))[:, None]-classes[None, :])
    loss = np.einsum("cs,ci,sa->ia", sign, w, cdf)
    result = linprog(loss.ravel(), A_eq=np.vstack([total, match]),
                     b_eq=np.r_[np.ones(depth), u], method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    return result.fun


def coordinate_trial(rng, trial):
    c = int(rng.integers(2, 6))
    k = int(rng.integers(c+1, 12))
    mode = ("full", "tie", "zero", "separate")[trial % 4]
    w = prices(rng, c, k, mode)
    obj = Coordinates(w)
    classes = np.repeat(np.arange(c), rng.integers(1, 4, c))
    m = len(classes)
    a = rng.dirichlet(np.full(m+1, .3), size=(3, k))
    # Include deterministic actions whose order can be violated.
    a[0] = np.eye(m+1)[rng.integers(0, m+1, k)]
    p = np.clip(a.cumsum(axis=-1)[..., :-1], 0., 1.)
    u = obj.encode(p, classes)
    after = obj.decode(u, classes)
    weights = rng.dirichlet(np.ones(len(p)))
    v = np.einsum("i,ij->j", weights, u)
    combined = obj.decode(v, classes)
    gap = abs(obj.encode(combined, classes)-v).max()
    old = np.einsum("ci,kij->kcj", w, p)
    new = np.einsum("ci,kij->kcj", w, after)
    mixed = np.einsum("ci,ij->cj", w, combined)
    sign = np.sign(np.arange(c)[:, None]-classes[None, :])
    violation = np.max(sign*(new-old))
    gain = sign*(np.einsum("i,icj->cj", weights, new)-mixed)
    joint = np.sum(sign*mixed)
    optimum = independent_action_lp(w, classes, v)
    comparison = abs(joint-optimum)
    grid = np.sort(rng.random(m+1))
    independent = rng.random(m)
    y = rng.random()
    hard = obj.actions(independent, classes, grid)
    answers = obj.decode(independent, classes, ordered=False)
    # On a grid the exact integral uses the length to the left and right of y.
    length = np.diff(grid)
    truth = np.clip(y-grid[:-1], 0., length)
    decomposed = (np.maximum(0., grid[0]-y)+np.maximum(0., y-grid[-1])+
                  np.sum(answers*truth+(1.-answers)*(length-truth), axis=1))
    crossing = max(0., -np.diff(hard).min())
    reconcile = max(0., np.max(abs(hard-y)-decomposed))
    if max(violation, -gain.min(), comparison, gap, crossing, reconcile) > 1.e-8:
        raise ArithmeticError("Coordinate assertion failed")
    return dict(trial=trial, mode=mode, classes=c, users=k, cuts=m, diagonal=gap,
                excess=violation, max_gain=gain.max(), convex_excess=-gain.min(),
                direct_lp_gap=comparison, order_excess=crossing, action_excess=reconcile)


def action_rows(t):
    """Enumerate all ordered binary policies and binary outcome priors at menu kinks.

    Same-class endpoint labels are limits as the prescribed physical cutoff approaches
    an endpoint. No half-space or hinge calculation from the price solver is used.
    """
    n = len(t)
    # For each policy, actions for all users in the menu.
    policies = np.array(list(combinations_with_replacement([0., 1.], n)))
    outcome = np.array([0., 1.])
    distance = abs(policies[:, :, None]-outcome)
    priors = np.r_[0., t, 1.]
    mass = np.column_stack([priors, 1.-priors])
    regimes = [(1.-t, t), (t, t), (1.-t, 1.-t)]
    out = []
    for w0, w1 in regimes:
        expected = np.einsum("ijy,jy,ky->kij", distance, np.column_stack((w0, w1)), mass)
        regret = expected-expected.min(axis=1, keepdims=True)
        out.append(regret.reshape(-1, n))
    return np.vstack(out)


def action_optimum(t):
    r = action_rows(t)
    active = r.max(axis=1) > 1.e-14
    v = r[active].max(axis=1)
    ans = linprog(np.ones(len(t)), A_ub=-r[active]/v[:, None], b_ub=-v, method="highs",
                  options={"dual_feasibility_tolerance": 1.e-9,
                           "primal_feasibility_tolerance": 1.e-9})
    if not ans.success:
        raise ArithmeticError(ans.message)
    return ans.fun


def physical_risk(rng, t, weights, draws):
    """Random physical labels, unobserved uncertainty, X in four states."""
    n = len(t)
    y = rng.uniform(size=(draws, 4, 9))
    p = rng.dirichlet(np.full(9, .25), size=(draws, 4))
    px = rng.dirichlet(np.ones(4), size=draws)
    threshold = rng.uniform(size=(draws, 1, 1))
    cost = np.where((y < threshold)[..., None], 1.-t, t)*p[..., None]
    reports = np.sort(rng.uniform(size=(draws, 4, n)), axis=-1)
    loss = np.sum(abs(y[..., None]-reports[..., None, :])*cost, axis=2)
    choices = np.einsum("dxjy,dxyt->dxjt", abs(y[..., :, None]-y[..., None, :]), cost)
    d = np.einsum("dx,dxt->dt", px, loss-choices.min(axis=2))
    rhs = np.einsum("jt,t->j", d, weights)
    return float((d.max(axis=1)**2-rhs).max())


def menu_trial(rng, trial, draws):
    regular = trial < 18
    t = (np.linspace(0., 1., trial+2) if regular else
         np.sort(rng.choice(np.arange(1001), int(rng.integers(2, 17)), replace=False))/1000.)
    ref = design(t)
    q, b = cost_rows(t)
    feasible = max(0., (b-np.einsum("ij,j->i", q, ref.masses)).max())
    dual = max(0., np.einsum("ij,i->j", q, ref.dual).max()-1.)
    direct = action_optimum(t)
    r = action_rows(t)
    gap = (r.max(axis=1)**2-np.einsum("ij,j->i", r, ref.masses)).max()
    physical = physical_risk(rng, t, ref.masses, draws)
    if regular:
        x = equally_spaced(len(t)-1)
        error = abs(ref.cost-x.sum())
        np.testing.assert_array_less(b-1.e-12, np.einsum("ij,j->i", q, x))
    else:
        error = np.nan
    if max(abs(direct-ref.cost), ref.cost-ref.lower, feasible, gap, dual, physical,
           error if regular else 0.) > 2.e-7:
        raise ArithmeticError("Menu comparison failed")
    uniform = (r.max(axis=1)**2/np.maximum(r.mean(axis=1), 1.e-16)).max()
    return dict(trial=trial, regular=regular, users=len(t), first=t[0], last=t[-1],
                action_laws=len(r), draws=draws, cost=ref.cost, equal_weight_cost=uniform,
                dual_gap=ref.cost-ref.lower, direct_gap=abs(ref.cost-direct), closed_gap=error,
                primal_excess=feasible, dual_excess=dual, witness_excess=gap,
                physical_max_difference=physical)


def run(folder, trials, menus, draws):
    folder.mkdir(parents=True, exist_ok=True)
    for name, n, procedure, seed in (("coordinates", trials, coordinate_trial, 225405),
                                     ("menus", menus, menu_trial, 226405)):
        rng = np.random.default_rng(seed)
        args = () if name == "coordinates" else (draws,)
        df = pd.DataFrame([procedure(rng, i, *args) for i in range(n)])
        df.to_csv(folder/(name+".csv"), index=False, float_format="%.17g")
        print(df.max().to_dict(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/price_checks"))
    parser.add_argument("--trials", type=int, default=1024)
    parser.add_argument("--menus", type=int, default=256)
    parser.add_argument("--draws", type=int, default=128)
    a = parser.parse_args()
    run(a.dest, a.trials, a.menus, a.draws)
