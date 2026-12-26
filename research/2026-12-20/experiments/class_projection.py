"""P245. Add classwise constraints robust to sequence reweighting."""
from dataclasses import dataclass
import sys

import numpy as np

from experiments import budget_replay, projection_replay as pr, refit_grid as gr
from experiments import regret_replay as rr, shortfall_replay as sr
from experiments.landmark import block_split
from experiments.ordered_pool import readout
from experiments.shortfall_projection import Band, Cut, design, movement, objective, solve


PRIMARY = "P245"
FOLDER = "class_projection"
# Basis, residual guard, mean-population set, mass ratio and perturbation unit.
SETTINGS = {
    PRIMARY: ("full", True, "both", 1.25, "sequence"),
    "P245_fixed": ("full", True, "both", 1., "sequence"),
    "P245_double": ("full", True, "both", 2., "sequence"),
    "P245_record": ("full", True, "both", 1.25, "record"),
    "P245_usual": ("full", True, "usual", 1.25, "sequence"),
    "P245_equal": ("full", True, "equal", 1.25, "sequence"),
    "P245_low": ("full", True, "low", 1., "sequence"),
    "P245_pooled": ("full", True, "pooled", 1., "sequence"),
    "P245_band": ("full", True, "none", 1., "sequence"),
    "P245_noband": ("full", False, "both", 1.25, "sequence"),
    "P245_length": ("length", True, "both", 1.25, "sequence"),
}
CHECK = "P245_band"
MATCH = {"P245_check": "P243", "P245_six": "P243_length"}
METHODS = (*SETTINGS, *MATCH)
SAVE = (PRIMARY, CHECK, "P245_fixed", "P245_usual", "P245_noband")
BASELINES = (*pr.BASELINES, ("projected_risk", pr.SAVE))


class Classes:
    """Each nonempty class has ordinary and equal-sequence averages."""
    def __init__(self, high, weights, groups):
        if (high.dtype != bool or high.ndim != 1 or not len(high)
                or weights.shape != high.shape or groups.shape != high.shape
                or np.any(weights <= 0.) or not np.isfinite([weights, groups]).all()):
            raise ValueError("Expected a Boolean class indicator and aligned groups and masses")
        inv = np.unique(groups, return_inverse=True)[1]
        self.group = inv
        self.mass = {"pooled": weights/weights.sum()}
        for name, mask in [("low", ~high), ("high", high)]:
            if not mask.any():
                continue
            w = weights*mask
            self.mass[name] = w/w.sum()
            total = np.bincount(inv, weights=w)[inv]
            equal = np.divide(w, total, out=np.zeros_like(w), where=total > 0.)
            self.mass["equal_"+name] = equal/equal.sum()

    def names(self, kind):
        if kind == "both":
            return tuple(k for k in self.mass if k != "pooled")
        if kind == "usual":
            return tuple(k for k in ("low", "high") if k in self.mass)
        if kind == "equal":
            return tuple(k for k in self.mass if k.startswith("equal_"))
        if kind in ("pooled", "low", "none"):
            return (kind,) if kind in self.mass else ()
        raise ValueError("Unknown class weighting")

    def adverse(self, key, delta, ratio, unit):
        """A separating witness for the sign of a ratio of weighted sums."""
        if not 1. <= ratio < np.inf or unit not in ("sequence", "record"):
            raise ValueError("Invalid mass shift")
        w = self.mass[key]
        if ratio == 1.:
            return w
        if unit == "sequence":
            increase = np.bincount(self.group, weights=w*delta)[self.group] > 0.
        else:
            increase = delta > 0.
        v = w*np.where(increase, ratio, 1.)
        return v/v.sum()

    def checks(self, delta, kind, ratio, unit):
        for name in self.names(kind):
            w = self.adverse(name, delta, ratio, unit)
            yield Cut(float(np.dot(w, delta)), w, 1.)


class Joint:
    """Combine the shortfall separator and mean-loss separation oracles."""
    cut = Band.cut

    def __init__(self, main, classes, *, guard, kind, ratio, unit):
        self.x = main.x
        self.main = main
        self.guard = guard
        self.classes = classes
        self.args = kind, ratio, unit

    def check(self, step):
        delta = abs(self.x+step)-abs(self.x)
        tests = list(self.classes.checks(delta, *self.args))
        if self.guard:
            # Any violated mean constraint is sufficient for another cut.
            hit = max(tests, key=lambda t: t.gap) if tests else None
            if hit is not None and hit.gap > 1.e-8:
                return hit
            tests.append(self.main.check(step))
        if not tests:
            return Cut(0., self.classes.mass["pooled"], 1.)
        return max(tests, key=lambda t: t.gap)


def update(ref, ordinary, high, scale, rules):
    values = {}
    for name, (shape, coef) in rules.items():
        point = ref+movement(design(ref, ordinary, high, scale, shape), coef)
        if (np.any(point < np.minimum(high, ref)-1.e-10)
                or np.any(point > np.maximum(high, ref)+1.e-10)):
            raise ArithmeticError("Extrapolation outside the original update")
        values[name] = point
    if set(values) != set(METHODS) or not np.isfinite(list(values.values())).all():
        raise ArithmeticError("Incomplete class-protected predictions")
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
        return update(ref, q[:, 2], readout(q, ref, self.plan), self.scale, self.rules)


def project(ref, ordinary, high, y, w, split, t, groups):
    main = pr.bands(ref, y, w, split)["mixed"]
    classes = Classes(y >= t, w, groups)
    scale = max(.0001, float(np.average(abs(ref-y), weights=w)))
    rules, checks = {}, []
    specs = {**SETTINGS, "P245_check": ("full", True, "none", 1., "sequence"),
             "P245_six": ("length", True, "none", 1., "sequence")}
    for name, (shape, guard, kind, ratio, unit) in specs.items():
        problem = Joint(main, classes, guard=guard, kind=kind, ratio=ratio, unit=unit)
        basis = design(ref, ordinary, high, scale, shape)
        cost = objective(basis, w, two_parts=name == "P245_check")
        sol = solve(problem, basis, cost)
        step = movement(basis, sol.coef)
        rules[name] = shape, sol.coef
        delta = abs(main.x+step)-abs(main.x)
        check = {k:float(np.dot(v, delta)) for k, v in classes.mass.items()}
        stress = max(z.gap for z in classes.checks(delta, "both", 1.25, "sequence"))
        checks.append(dict(method=name, shape=shape, guard=guard, kind=kind, ratio=ratio,
                            shift=unit, scale_loss=scale, objective=sol.value, upper=sol.upper,
                            cuts=sol.cuts, fallback=sol.fallback, achieved=sol.gap,
                            fraction=abs(step).sum()/max(abs(high-ref).sum(), 1.e-15),
                            band=main.check(step).gap, adverse=stress, **check,
                            **{f"beta_{k}": z for k, z in enumerate(sol.coef)}))
    return scale, rules, checks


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
    scale, rules, checks = project(ref, ordinary, high, y, w, split, t, groups)
    reports = update(ref, ordinary, high, scale, rules)
    logs = []
    for name, point in reports.items():
        delta = abs(ref-y)-abs(point-y)
        logs.append(dict(method=name, first=plan[0], second=plan[1], share=plan[2],
                         high_gain=np.average(delta*(y >= t), weights=w),
                         gain=np.average(delta, weights=w)))
    return Policy(tree, t, plan, scale, rules, logs, checks)


if __name__ == "__main__":
    budget_replay.run(sys.modules[__name__])
