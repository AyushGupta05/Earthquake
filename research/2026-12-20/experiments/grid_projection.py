"""P248. Project from an initial decision on the learned reporting grid."""
from dataclasses import dataclass
import sys

import numpy as np

from experiments import budget_replay, class_projection as cp, pool_projection as pp
from experiments import projection_replay as pr, refit_grid as gr
from experiments import regret_replay as rr, shortfall_replay as sr
from experiments.landmark import block_split
from experiments.local_direction import scale_grid, snap
from experiments.ordered_pool import readout
from experiments.shortfall_projection import design, movement, objective, solve


PRIMARY = "P248"
FOLDER = "grid_projection"
# Anchor progress toward h, use of label resolution, set of constraints.
CONFIG = {
    PRIMARY: (.25, True, cp.PRIMARY),
    "P248_continuous": (.25, False, cp.PRIMARY),
    "P248_zero": (0., True, cp.PRIMARY),
    "P248_eighth": (.125, True, cp.PRIMARY),
    "P248_half": (.5, True, cp.PRIMARY),
    "P248_noband": (.25, True, "P245_noband"),
    "P248_band": (.25, True, "P245_band"),
    "P248_old": (0., False, cp.PRIMARY),
}
CHECK = "P248_quarter"
MATCH = {"P248_old": "P246", "P248_plain": "P246_plain"}
METHODS = (*CONFIG, CHECK, "P248_quarter_raw", "P248_plain", "P248_pool",
           "P248_rounded", "P248_raw8", "P248_raw2")
SAVE = (PRIMARY, CHECK, "P248_pool", "P248_continuous")
BASELINES = (*pp.BASELINES, ("pool_projection", pp.SAVE))


def points(pool, ordinary, proposal, frac, grid):
    if (frac not in (0., .125, .25, .5) or grid not in (0., 10., 100., 1000.)
            or pool.shape != proposal.shape or pool.shape != ordinary.shape
            or pool.ndim != 1 or not np.isfinite([pool, ordinary, proposal]).all()):
        raise ValueError("Invalid starting decision")
    a = snap(sr.interpolate(pool, proposal, frac), grid)
    return a, snap(ordinary, grid), snap(proposal, grid)


def evaluate(pool, ordinary, h, k, rules):
    out = {}
    for name, (frac, discrete, _) in CONFIG.items():
        args = points(pool, ordinary, h, frac, k if discrete else 0.)
        out[name] = pp.value(*args, *rules[name])
    v = sr.interpolate(pool, h, .25)
    out.update(P248_quarter=snap(v, k), P248_quarter_raw=v, P248_plain=h,
               P248_pool=snap(pool, k), P248_rounded=snap(out["P248_old"], k),
               P248_raw8=snap(sr.interpolate(pool, h, .125), k),
               P248_raw2=snap(sr.interpolate(pool, h, .5), k))
    if set(out) != set(METHODS) or not np.isfinite(list(out.values())).all():
        raise ArithmeticError("Missing or nonfinite predictions")
    return out


def project(pool, ordinary, h, y, w, split, t, groups, k):
    classes = cp.Classes(y >= t, w, groups)
    rules, checks = {}, []
    for name, (frac, discrete, mode) in CONFIG.items():
        a, m, b = points(pool, ordinary, h, frac, k if discrete else 0.)
        scale = max(.0001, float(np.average(abs(a-y), weights=w)))
        main = pr.bands(a, y, w, split)["mixed"]
        _, guard, kind, ratio, unit = cp.SETTINGS[mode]
        problem = cp.Joint(main, classes, guard=guard, kind=kind, ratio=ratio, unit=unit)
        basis = design(a, m, b, scale)
        s = solve(problem, basis, objective(basis, w, two_parts=False))
        rules[name] = scale, s.coef
        step = movement(basis, s.coef)
        delta = abs(a+step-y)-abs(a-y)
        stress = max(z.gap for z in classes.checks(delta, "both", 1.25, "sequence"))
        checks.append(dict(method=name, start=frac, resolution=1./k if k and discrete else 0.,
                           mode=mode, scale_loss=scale, objective=s.value, upper=s.upper,
                           cuts=s.cuts, fallback=s.fallback, achieved=s.gap,
                           fraction=abs(step).sum()/max(abs(b-a).sum(), 1.e-15),
                           changed=int((abs(step) > 1.e-9).sum()), band=main.check(step).gap,
                           adverse=stress, **{f"beta_{i}": z for i, z in enumerate(s.coef)}))
    return rules, checks


@dataclass
class Policy:
    tree: object
    t: float
    plan: tuple
    scale: float
    rules: dict
    logs: list
    checks: list

    def apply(self, f, ref, pool, inputs):
        change = gr.infer(self.tree, inputs["P15"])
        _, q = sr.menu(f, ref, pool, self.t, change, "plain")
        h = readout(pp.swap(q), pool, self.plan)
        return evaluate(pool, q[:, 2], h, self.scale, self.rules)


def fit(f, ref, pool, y, t, w, groups, inputs):
    ref, pool, y, w = (f.vector(a) for a in (ref, pool, y, w))
    x = inputs["P15"]
    if (np.shape(groups) != (f.n,) or (w <= 0.).any() or not np.isfinite(t)
            or len(x) != f.n):
        raise ValueError("Invalid decision panel")
    split = block_split(groups)
    tree, change = sr.calibration(f, x, y, t, w, split)
    law, q = sr.menu(f, ref, pool, t, change, "plain")
    menu = pp.swap(q)
    plan = rr.select(gr.gains(law, menu, y, t, w, groups, split)["main"])
    h = readout(menu, pool, plan)
    k = scale_grid(y)
    rules, checks = project(pool, menu[:, 2], h, y, w, split, t, groups, k)
    out = evaluate(pool, menu[:, 2], h, k, rules)
    logs = []
    for name, point in out.items():
        delta = abs(pool-y)-abs(point-y)
        logs.append(dict(method=name, first=plan[0], second=plan[1], share=plan[2],
                         grid=k, gain=np.average(delta, weights=w),
                         high_gain=np.average(delta*(y >= t), weights=w)))
    return Policy(tree, t, plan, k, rules, logs, checks)


if __name__ == "__main__":
    budget_replay.run(sys.modules[__name__])
