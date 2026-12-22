"""P243. Learn the retained length of each proposed movement under paired constraints."""
from dataclasses import dataclass
import sys

import numpy as np

from experiments import budget_replay, refit_grid as gr, regret_replay as rr, shortfall_replay as sr
from experiments.landmark import block_split
from experiments.ordered_pool import readout
from experiments.shortfall_projection import Band, design, movement, objective, solve


PRIMARY = "P243"
FOLDER = "projected_risk"
# Shape, constraint, normalize separately by source.
SETTINGS = {
    PRIMARY: ("full", "mixed", True),
    "P243_one": ("all", "mixed", False),
    "P243_sign": ("sign", "mixed", False),
    "P243_length": ("length", "mixed", False),
    "P243_source": ("source", "mixed", True),
    "P243_record": ("full", "mixed", False),
    "P243_pool": ("full", "pool", True),
    "P243_single": ("full", "single", True),
    "P243_half": ("full", "half", True),
    "P243_mean": ("full", "mean", True),
}
MATCH = {"P243_plain": "P241_plain", "P243_ordinary": "P241_ordinary"}
CHECK = "P243_plain"
METHODS = (*SETTINGS, *MATCH)
SAVE = (PRIMARY, "P243_length", "P243_pool", "P243_half", "P243_mean")
BASELINES = (*sr.BASELINES, ("shortfall_risk", sr.SAVE))


def bands(ref, y, w, split):
    if (ref.shape != y.shape or ref.shape != w.shape or ref.shape != split.shape
            or np.any(w <= 0.) or set(split) != {0, 1, 2}):
        raise ValueError("Need three nonempty populations with positive mass")
    blocks = np.array([(split == i)*w for i in range(3)])
    blocks /= blocks.sum(axis=1, keepdims=True)
    pop = w[None, :]/w.sum()
    return dict(mixed=Band(ref-y, blocks), pool=Band(ref-y, pop),
                single=Band(ref-y, blocks, mixed=False),
                half=Band(ref-y, .5*blocks+.5*pop), mean=Band(ref-y, blocks, mean=w))


def render(ref, ordinary, high, scale, rules):
    values = {"P243_plain": high, "P243_ordinary": ordinary}
    for name, coef in rules.items():
        basis = design(ref, ordinary, high, scale, SETTINGS[name][0])
        values[name] = ref+movement(basis, coef)
        if (np.any(values[name] < np.minimum(high, ref)-1.e-10)
                or np.any(values[name] > np.maximum(high, ref)+1.e-10)):
            raise ArithmeticError("Issued forecast outside allowed segment")
    if set(values) != set(METHODS) or not np.isfinite(list(values.values())).all():
        raise ArithmeticError("Missing projection")
    return values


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
        h = gr.infer(self.tree, inputs["P15"])
        _, q = sr.menu(f, ref, pool, self.t, h, "plain")
        return render(ref, q[:, 2], readout(q, ref, self.plan), self.scale, self.rules)


def project(ref, ordinary, high, y, w, split):
    risks = bands(ref, y, w, split)
    main = risks["mixed"]
    scale = max(.0001, float(np.average(abs(ref-y), weights=w)))
    rules, checks = {}, []
    for name, (shape, kind, parts) in SETTINGS.items():
        basis = design(ref, ordinary, high, scale, shape)
        cost = objective(basis, w, parts)
        solution = solve(risks[kind], basis, cost)
        step = movement(basis, solution.coef)
        rules[name] = solution.coef
        checks.append(dict(method=name, shape=shape, constraint=kind, unit=scale,
                     objective=solution.value, upper=solution.upper, cuts=solution.cuts,
                     fallback=solution.fallback, achieved=solution.gap, p=solution.fraction,
                     mixed=main.check(step).gap, pooled=risks["pool"].check(step).gap,
                     fraction=abs(step).sum()/max(abs(high-ref).sum(), 1.e-15),
                     **{f"beta_{k}": z for k, z in enumerate(solution.coef)}))
    return scale, rules, checks, main


def fit(f, ref, pool, y, t, w, groups, inputs):
    ref, pool, y, w = (f.vector(a) for a in (ref, pool, y, w))
    x = inputs["P15"]
    if (np.shape(groups) != (f.n,) or (w <= 0.).any() or not np.isfinite(t)
            or len(x) != f.n):
        raise ValueError("Invalid calibration roles")
    split = block_split(groups)
    tree, change = sr.calibration(f, x, y, t, w, split)
    law, candidates = sr.menu(f, ref, pool, t, change, "plain")
    plan = rr.select(gr.gains(law, candidates, y, t, w, groups, split)["main"])
    ordinary, high = candidates[:, 2], readout(candidates, ref, plan)
    scale, rules, checks, main = project(ref, ordinary, high, y, w, split)
    reports = render(ref, ordinary, high, scale, rules)
    logs = []
    for name, point in reports.items():
        delta = abs(ref-y)-abs(point-y)
        logs.append(dict(method=name, first=plan[0], second=plan[1], share=plan[2],
                         high_gain=np.average(delta*(y >= t), weights=w),
                         gain=np.average(delta, weights=w), main=main.check(point-ref).gap))
    return Policy(tree, t, plan, scale, rules, logs, checks)


if __name__ == "__main__":
    budget_replay.run(sys.modules[__name__])
