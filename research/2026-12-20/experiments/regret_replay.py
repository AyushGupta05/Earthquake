"""P235. Forecast with two competing distributions, fitted outside each block."""
from dataclasses import dataclass
import sys

import numpy as np

from experiments import budget_replay, probe, refit_grid as gr, secant
from experiments.frontier import wmed
from experiments.landmark import block_split
from experiments.ordered_pool import choose, readout
from experiments.regret_median import Pair


PRIMARY = "P235"
FOLDER = "regret_risk"
K = np.r_[secant.RATIOS, 48., 64., 96., 128., 192., 256.]
N = len(secant.RATIOS)
# Method -> (issued candidate family, plug-in law, number of price options).
RECIPES = {
    PRIMARY: ("robust", "mid", len(K)),
    "P235_mid": ("mid", "mid", len(K)),
    "P235_average": ("average", "mid", len(K)),
    "P235_learned": ("learned", "learned", len(K)),
    "P235_probe": ("probe", "probe", len(K)),
    "P235_normal": ("normal", "mid", len(K)),
    "P235_zero": ("zero", "zero", len(K)),
    "P235_old": ("robust", "mid", N),
    "P235_learned_old": ("learned", "learned", N),
    "P235_fixed": ("fixed", "center", len(K)),
    "P235_center": ("center", "center", len(K)),
}
METHODS = (*RECIPES, "P235_model", "P235_direct", "P235_same_mid", "P235_same_average",
           "P235_ratio1", "P235_ratio4")
CHECK = "P235_learned_old"
MATCH = {CHECK: "P233_old"}
SAVE = (PRIMARY, "P235_mid", "P235_average", "P235_learned", "P235_old")
BASELINES = (*gr.BASELINES, ("refit_risk", ("P233", "P233_old", "P233_half", "P233_full")))


@dataclass
class Models:
    tree: object
    c: float
    old: object

    def predict(self, x):
        h = gr.infer(self.tree, x)
        prior = .5*gr.infer(self.old, x)
        learned = self.c*h
        return {"probe": prior, "learned": learned, "mid": .5*(prior+learned),
                "zero": np.zeros_like(h), "center": .75*h, "half": .5*h, "full": h}


def fit_blocks(f, ref, x, y, t, w, split):
    num, load = secant.contrast(f, y, t, [1.])
    maps = {}
    log = []
    for b, use, tree, c in gr.nested(x, w, num[:, 0], load[:, 0], split):
        old = probe.fit(secant.subset(f, use), ref[use], t, {"P15": x[use]},
                        y[use], w[use], "P15")
        model = Models(tree, c, old.tree)
        log.append(dict(block=b, n_train=int(use.sum()), coefficient=c))
        if b == -1:
            break
        for key, v in model.predict(x[~use]).items():
            if key not in maps:
                maps[key] = np.full(f.n, np.nan)
            maps[key][~use] = v
    if not np.isfinite(list(maps.values())).all():
        raise ArithmeticError("Missing out-of-sequence distribution")
    return model, maps, log


def menus(f, maps, t, diagnostics=False):
    def pair(a, b):
        return Pair.fit(probe.warp(f, maps[a]), probe.warp(f, maps[b]), t, K)
    z = pair("probe", "learned")
    actions = dict(probe=z.a.q, learned=z.b.q, robust=z.balance(),
                   normal=z.balance(True), average=.5*(z.a.q+z.b.q))
    actions["mid"] = wmed(probe.warp(f, maps["mid"]), t, K)
    actions["zero"] = wmed(f, t, K)
    actions["fixed"] = pair("half", "full").balance()
    actions["center"] = wmed(probe.warp(f, maps["center"]), t, K)
    info = {}
    if diagnostics:
        value = z.worst(actions["robust"])
        info.update(worst=float(value.mean()), count=value.size)
        for key in ("mid", "average", "learned", "probe", "normal"):
            d = abs(actions[key]-actions["robust"])
            gain = z.worst(actions[key])-value
            if gain.min() < -1.e-8:
                raise ArithmeticError("Increased worst regret")
            info.update({key+"_distance": d.mean(), key+"_changes": int((d > 1.e-3).sum()),
                         key+"_gain": gain.mean(), key+"_improved": int((gain > 1.e-9).sum())})
    return actions, info


def build(actions, key, ref, pool, size):
    return np.column_stack((ref, pool, actions[key][:, :size]))


@dataclass
class Policy:
    model: Models
    t: float
    plans: dict
    logs: list
    checks: list

    def apply(self, f, ref, pool, inputs):
        maps = self.model.predict(inputs["P15"])
        actions, _ = menus(f, maps, self.t)
        out = {}
        for key, (source, plan) in self.plans.items():
            q = build(actions, source, ref, pool, len(K))
            out[key] = readout(q, ref, plan)
        return out


def select(g):
    if (g.ndim != 2 or g.shape[0] != 2 or g.shape[1] not in (N+2, len(K)+2)
            or not np.isfinite(g).all() or g[:, 0].any()):
        raise ValueError("Invalid gain menu")
    if not np.any(g[1]):
        k = int(np.argmax(g[0]))
        return k, k, 0.
    return choose(-g, np.zeros(2), True)


def fit(f, ref, pool, y, t, w, groups, inputs):
    ref, pool, y, w = (f.vector(a) for a in (ref, pool, y, w))
    x = inputs["P15"]
    if (np.shape(groups) != (f.n,) or (w <= 0.).any() or not np.isfinite(t)
            or len(x) != f.n):
        raise ValueError("Invalid roles")
    split = block_split(groups)
    model, theta, log = fit_blocks(f, ref, x, y, t, w, split)
    actions, info = menus(f, theta, t, True)
    log[-1].update(info)
    labels = ["mix", "pool", *(f"k{r:g}" for r in K)]
    plans, rows = {}, []
    for key, (source, law, size) in RECIPES.items():
        q = build(actions, source, ref, pool, size)
        dist = f if law == "zero" else probe.warp(f, theta[law])
        scores = gr.gains(dist, q, y, t, w, groups, split)
        for kind, g in scores.items():
            if key != PRIMARY and kind != "main":
                continue
            method = key if kind == "main" else PRIMARY+"_"+kind
            i, j, a = select(g)
            plans[method] = (source, (i, j, a))
            both = (1.-a)*g[:, max(0, i)]+a*g[:, max(0, j)]
            rows.append(dict(method=method, first=labels[max(0, i)], second=labels[max(0, j)],
                             gain=both[0], high_gain=both[1], share=a,
                             coefficient=model.c, source=source, law=law))
    for key in ("mid", "average"):
        plans["P235_same_"+key] = (key, plans[PRIMARY][1])
    for ratio in (1., 4.):
        i = labels.index(f"k{ratio:g}")
        plans[f"P235_ratio{ratio:g}"] = ("robust", (i, i, 0.))
    if set(plans) != set(METHODS):
        raise ArithmeticError("Incomplete recipe set")
    return Policy(model, t, plans, rows, log)


if __name__ == "__main__":
    budget_replay.run(sys.modules[__name__])
