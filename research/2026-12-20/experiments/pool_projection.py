"""P246. Change the reference for choosing and limiting a shift, independently."""
from dataclasses import dataclass
import sys

import numpy as np

from experiments import budget_replay, class_projection as cp, projection_replay as pr
from experiments import refit_grid as gr, regret_replay as rr, shortfall_replay as sr
from experiments.landmark import block_split
from experiments.ordered_pool import readout
from experiments.shortfall_projection import design, movement, objective, solve


PRIMARY = "P246"
FOLDER = "pool_projection"
# Order is important. The second projection consumes the original protected decision.
# Each row specifies the reference for protection, the proposal, the P245 settings.
CONFIG = {
    PRIMARY: ("pool", "pool", cp.PRIMARY),
    "P246_old": ("mix", "mix", cp.PRIMARY),
    "P246_price": ("mix", "pool", cp.PRIMARY),
    "P246_protect": ("pool", "mix", cp.PRIMARY),
    "P246_fixed": ("pool", "pool", "P245_fixed"),
    "P246_band": ("pool", "pool", "P245_band"),
    "P246_noband": ("pool", "pool", "P245_noband"),
    "P246_twice": ("pool", "P246_old", cp.PRIMARY),
}
MATCH = {"P246_old": "P245", "P246_ordinary": "P241_ordinary"}
CHECK = "P246_old"
METHODS = (*CONFIG, "P246_plain", "P246_half", "P246_quarter", "P246_average",
           "P246_ordinary")
SAVE = (PRIMARY, "P246_price", "P246_protect", "P246_band", "P246_plain")
BASELINES = (*cp.BASELINES, ("class_projection", cp.SAVE))


def swap(q):
    a = q.copy()
    a[:, :2] = q[:, 1::-1]
    return a


def endpoints(menu, plans):
    candidates = {"mix": menu, "pool": swap(menu)}
    base = {k:v[:, 0] for k, v in candidates.items()}
    h = {k:readout(v, base[k], plans[k]) for k, v in candidates.items()}
    return base, h


def value(ref, ordinary, proposal, scale, coef):
    step = movement(design(ref, ordinary, proposal, scale), coef)
    q = ref+step
    if (np.any(q < np.minimum(ref, proposal)-1.e-10)
            or np.any(q > np.maximum(ref, proposal)+1.e-10)):
        raise ArithmeticError("Projection exceeds interval")
    return q


def report(menu, plans, rules):
    base, h = endpoints(menu, plans)
    m = menu[:, 2]
    for name, (ref, key, _) in CONFIG.items():
        h[name] = value(base[ref], m, h[key], *rules[name])
    x = {k:h[k] for k in CONFIG}
    x.update(P246_plain=h["pool"], P246_ordinary=m,
             P246_half=sr.interpolate(base["pool"], h["pool"], .5),
             P246_quarter=sr.interpolate(base["pool"], h["pool"], .25),
             P246_average=sr.interpolate(x[CHECK], x[PRIMARY], .5))
    if set(x) != set(METHODS) or not np.isfinite(list(x.values())).all():
        raise ArithmeticError("Incomplete reports")
    return x


@dataclass
class Policy:
    tree: object
    t: float
    plans: dict
    rules: dict
    logs: list
    checks: list

    def apply(self, f, ref, pool, inputs):
        h = gr.infer(self.tree, inputs["P15"])
        _, q = sr.menu(f, ref, pool, self.t, h, "plain")
        return report(q, self.plans, self.rules)


def project(menu, plans, y, w, split, t, groups):
    base, h = endpoints(menu, plans)
    main = {k:pr.bands(r, y, w, split)["mixed"] for k, r in base.items()}
    scale = {k:max(.0001, float(np.average(abs(r-y), weights=w))) for k, r in base.items()}
    classes = cp.Classes(y >= t, w, groups)
    m = menu[:, 2]
    rules, checks = {}, []
    for name, (ref, key, mode) in CONFIG.items():
        _, guard, kind, ratio, unit = cp.SETTINGS[mode]
        constraint = cp.Joint(main[ref], classes, guard=guard, kind=kind,
                              ratio=ratio, unit=unit)
        a, b = base[ref], h[key]
        basis = design(a, m, b, scale[ref])
        sol = solve(constraint, basis, objective(basis, w, two_parts=False))
        rules[name] = scale[ref], sol.coef
        h[name] = value(a, m, b, *rules[name])
        step = h[name]-a
        delta = abs(h[name]-y)-abs(a-y)
        stress = max(z.gap for z in classes.checks(delta, "both", 1.25, "sequence"))
        checks.append(dict(method=name, anchor=ref, proposal=key, mode=mode,
                            scale_loss=scale[ref], objective=sol.value, upper=sol.upper,
                            cuts=sol.cuts, fallback=sol.fallback, achieved=sol.gap,
                            fraction=abs(step).sum()/max(abs(b-a).sum(), 1.e-15),
                            changed=int((abs(step) > 1.e-9).sum()),
                            band=main[ref].check(step).gap, adverse=stress,
                            **{f"beta_{k}": z for k, z in enumerate(sol.coef)}))
    return rules, checks


def fit(f, ref, pool, y, t, w, groups, inputs):
    ref, pool, y, w = (f.vector(a) for a in (ref, pool, y, w))
    x = inputs["P15"]
    if (np.shape(groups) != (f.n,) or (w <= 0.).any() or not np.isfinite(t)
            or len(x) != f.n):
        raise ValueError("Invalid calibration roles")
    split = block_split(groups)
    tree, change = sr.calibration(f, x, y, t, w, split)
    law, menu = sr.menu(f, ref, pool, t, change, "plain")
    plans = {key:rr.select(gr.gains(law, z, y, t, w, groups, split)["main"])
             for key, z in (("mix", menu), ("pool", swap(menu)))}
    rules, checks = project(menu, plans, y, w, split, t, groups)
    reports = report(menu, plans, rules)
    logs = []
    for name, point in reports.items():
        row = dict(method=name)
        for key, r in (("mix", ref), ("pool", pool)):
            delta = abs(r-y)-abs(point-y)
            for field, param in zip(("first", "second", "share"), plans[key], strict=True):
                row[key+"_"+field] = param
            row[key+"_gain"] = np.average(delta, weights=w)
            row[key+"_high_gain"] = np.average(delta*(y >= t), weights=w)
        logs.append(row)
    return Policy(tree, t, plans, rules, logs, checks)


if __name__ == "__main__":
    budget_replay.run(sys.modules[__name__])
