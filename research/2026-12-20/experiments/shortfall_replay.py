"""P241. Choose how far the station moves with paired residual-tail constraints."""
from dataclasses import dataclass
import sys

import numpy as np

from experiments import budget_replay, probe, refit_grid as gr, regret_replay as rr, secant
from experiments.frontier import wmed
from experiments.landmark import block_split
from experiments.ordered_pool import readout
from experiments.paired_shortfall import Tail, worst


PRIMARY = "P241"
FOLDER = "shortfall_risk"
MODES = ("mixed", "reference", "single", "ends", "pool", "sequence")
GUARD = {k: PRIMARY if k == "mixed" else PRIMARY+"_"+k for k in MODES}
CHECK = PRIMARY+"_plain"
MATCH = {PRIMARY+"_zero": "P228_base"}
STRENGTH = {"plain": .75, "half": .5, "full": 1., "zero": 0.}
METHODS = (*GUARD.values(), *(PRIMARY+"_"+k for k in STRENGTH),
           PRIMARY+"_ordinary", PRIMARY+"_middle", PRIMARY+"_root")
SAVE = (PRIMARY, CHECK, PRIMARY+"_ordinary", PRIMARY+"_pool", PRIMARY+"_single")
BASELINES = (*rr.BASELINES, ("regret_risk", ("P235", "P235_mid", "P235_learned")))
TOL = 1.e-10


def interpolate(x, y, share):
    if not 0. <= share <= 1.:
        raise ValueError("Expected a convex combination")
    return x if not share else (y if share == 1. else x+(y-x)*share)


def edge(check, initial, high, steps=20):
    """Find the last feasible interpolation from a verified starting point."""
    if steps < 1 or check(initial).value > TOL:
        raise ValueError("Need a feasible anchor and positive step count")
    if check(high).value <= TOL:
        return 1.
    a, b = 0., 1.
    for _ in range(steps):
        r = .5*(a+b)
        if check(interpolate(initial, high, r)).value <= TOL:
            a = r
        else:
            b = r
    return a


class Population:
    def __init__(self, y, ref, weights, groups, split, mode):
        if (mode not in MODES or not (y.shape == ref.shape == weights.shape
                                      == groups.shape == split.shape)
                or y.ndim != 1 or (weights <= 0.).any()
                or not np.isfinite([y, ref, weights, groups, split]).all()
                or set(split) != {0, 1, 2}):
            raise ValueError("Unrecognized calibration population")
        seq, idx = np.unique(groups, return_inverse=True)
        mass = weights
        if mode == "sequence":
            total = np.bincount(idx, weights=weights, minlength=len(seq))
            mass = weights/total[idx]
        self.masks = ([np.ones(len(y), bool)] if mode == "pool"
                      else [split == i for i in (0, 1, 2)])
        self.y, self.mass, self.mode = y, mass, mode
        self.ref = self.tails(ref)

    def tails(self, q):
        return [Tail.fit(abs(self.y[m]-q[m]), self.mass[m]) for m in self.masks]

    def __call__(self, q):
        a = self.tails(q)
        if self.mode == "ends":
            return max((worst(a, self.ref, p, p) for p in (.01, .05)), key=lambda r: r.value)
        return worst(a, self.ref, mixed=self.mode != "single")


def constrain(ref, ordinary, proposal, y, weights, groups, split):
    rules, logs = {}, []
    main = Population(y, ref, weights, groups, split, "mixed")
    for mode in MODES:
        risk = main if mode in ("mixed", "reference") else Population(
            y, ref, weights, groups, split, mode)
        base = risk(ordinary)
        use_ref = mode == "reference" or base.value > TOL
        anchor = ref if use_ref else ordinary
        fraction = edge(risk, anchor, proposal)
        point = interpolate(anchor, proposal, fraction)
        start, end = risk(proposal), risk(point)
        if end.value > TOL:
            raise ArithmeticError("Constraint violated on the training calibration sample")
        rules[GUARD[mode]] = (use_ref, fraction)
        logs.append(dict(method=GUARD[mode], fallback=use_ref, fraction=fraction,
                         initial=base.value, proposal=start.value, achieved=end.value,
                         worst_mass=end.fraction, first_group=end.first,
                         second_group=end.second, share=end.share,
                         main=main(point).value, shift=abs(point-proposal).mean()))
    return rules, logs


def calibration(f, x, y, t, w, split):
    num, load = secant.contrast(f, y, t, [1.])
    change = np.full(len(y), np.nan)
    for b in (0, 1, 2, -1):
        use = split != b
        tree = secant.regress(x[use], w[use], num[use, 0], load[use, 0])
        if b != -1:
            change[~use] = gr.infer(tree, x[~use])
    if not np.isfinite(change).all():
        raise ArithmeticError("Missing out-of-block correction")
    return tree, change


def menu(f, ref, pool, t, h, key):
    strength = STRENGTH[key]
    law = probe.warp(f, strength*h)
    ratios = secant.RATIOS if key == "zero" else rr.K
    return law, np.column_stack((ref, pool, wmed(law, t, ratios)))


def predictions(f, ref, pool, t, h, plans):
    out = {}
    for key, plan in plans.items():
        law, q = menu(f, ref, pool, t, h, key)
        z = readout(q, ref, plan)
        out[PRIMARY+"_"+key] = z
        if key == "plain":
            out[PRIMARY+"_ordinary"] = q[:, 2]
            out[PRIMARY+"_middle"] = interpolate(q[:, 2], z, .5)
            root = np.column_stack((ref, pool, wmed(law, t, np.sqrt(rr.K))))
            out[PRIMARY+"_root"] = readout(root, ref, plan)
    return out


def combined(out, ref, rules):
    for method, (use_ref, fraction) in rules.items():
        initial = ref if use_ref else out[PRIMARY+"_ordinary"]
        out[method] = interpolate(initial, out[CHECK], fraction)
    if set(out) != set(METHODS) or not np.isfinite(list(out.values())).all():
        raise ArithmeticError("Missing report")
    return out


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
        return combined(predictions(f, ref, pool, self.t, h, self.plans), ref, self.rules)


def fit(f, ref, pool, y, t, w, groups, inputs):
    ref, pool, y, w = (f.vector(a) for a in (ref, pool, y, w))
    x = inputs["P15"]
    if (np.shape(groups) != (f.n,) or (w <= 0.).any() or not np.isfinite(t)
            or len(x) != f.n):
        raise ValueError("Invalid calibration roles")
    split = block_split(groups)
    tree, change = calibration(f, x, y, t, w, split)
    plans = {}
    for k in STRENGTH:
        law, q = menu(f, ref, pool, t, change, k)
        gains = gr.gains(law, q, y, t, w, groups, split)["main"]
        plans[k] = rr.select(gains)
    raw = predictions(f, ref, pool, t, change, plans)
    rules, checks = constrain(ref, raw[PRIMARY+"_ordinary"], raw[CHECK], y, w, groups, split)
    proposals = combined(raw, ref, rules)
    main = Population(y, ref, w, groups, split, "mixed")
    names = ["mix", "pool", *(f"k{r:g}" for r in rr.K)]
    logs = []
    for name in METHODS:
        key = name.removeprefix(PRIMARY+"_")
        i, j, a = plans.get(key, plans["plain"])
        gap = main(proposals[name])
        delta = abs(ref-y)-abs(proposals[name]-y)
        logs.append(dict(method=name, plan_source=key if key in plans else "plain",
                         first=names[max(i, 0)], second=names[max(j, 0)], share=a,
                         high_gain=np.average(delta*(y >= t), weights=w),
                         gain=np.average(delta, weights=w), main=gap.value))
    return Policy(tree, t, plans, rules, logs, checks)


if __name__ == "__main__":
    budget_replay.run(sys.modules[__name__])
