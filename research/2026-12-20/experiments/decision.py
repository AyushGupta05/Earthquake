"""Frozen decisions at ONE deadline. No access to outcomes, future PMFs, or test statistics.

Use load_decision(results, "geofon", 0, 1)(batch) with five N x 101
three-seed histograms of the same dtype and grid as in the experiment.
"""
from dataclasses import dataclass, fields
import json
from pathlib import Path

import numpy as np

from experiments.anchored import Anchored
from experiments.confirm import RHO
from experiments.consensus import combine
from experiments.dominance import Dominance
from experiments.guarded import Solution, apply
from experiments.pricing import choose, guarded_cap
from experiments.projection import UniformBins
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.screen import HEADS
from experiments.signs import SignFit, features
from experiments.stress import both_preserved

CUTOFF = {**THRESHOLDS, "geofon_local": 7, "ceed_local": 5}
FREE = ("mix", "mixgr", "mixdgr")


def _check(masses, keys):
    if set(masses) != set(keys):
        raise ValueError(f"Need exactly the heads {keys}")
    p = {h: np.asarray(masses[h]) for h in keys}
    shape = p[keys[0]].shape
    if len(shape) != 2 or not shape[0] or shape[1] != 101:
        raise ValueError("Expected a nonempty batch with 101 bins at one deadline")
    for h, v in p.items():
        if (v.shape != shape or not np.isfinite(v).all() or (v < 0).any()
                or (v.sum(1, dtype=float) <= 0).any()):
            raise ValueError(f"Incompatible or invalid probabilities for {h}")
    return p


def free_only(masses, threshold):
    """F requires three free heads and no fitted parameters."""
    if not np.isfinite(threshold) or threshold < 3.95:
        raise ValueError("Invalid high threshold")
    p = _check(masses, FREE)
    r = median(p["mix"]).astype(float)
    center = UniformBins(np.mean(list(p.values()), axis=0, dtype=float))
    cap = np.minimum(np.maximum(r, 2*threshold-r), guarded_cap(r))
    return center.quantile(.47).clip(r, cap)


@dataclass(frozen=True)
class Decision:
    threshold: int
    guard: Solution
    sign: SignFit
    anchor_price: float

    def __call__(self, masses):
        p = _check(masses, HEADS)
        r = median(p["mix"]).astype(float)
        t = self.threshold
        f = UniformBins(np.mean(list(p.values()), axis=0, dtype=float))
        rule = Dominance(f, r, t, RHO)
        p2 = choose(rule, self.guard.price)
        p3 = apply(rule, self.guard) if self.guard.scale != 1 or any(self.guard.multipliers) else p2
        x, q = features(f, r, t)
        p4 = choose(Anchored(f, r, t, self.sign.prob(x, q), RHO), self.anchor_price)
        free = free_only({h: p[h] for h in FREE}, t)
        p5 = combine(r, free, p3, p4, t)
        return dict(mix=r, free_no_price=free, P2=p2, P3=p3, P4=p4, P5=p5,
                    P5_margin_both=both_preserved(r, p5, t))


def load_decision(results, catalogue, fold, seconds):
    """Use the same fold's heads and decision. Files are needed only at load time."""
    if catalogue not in CUTOFF or fold not in range(5) or seconds not in DURATIONS:
        raise ValueError("Invalid experimental setting")
    t = CUTOFF[catalogue]
    tag = f"{catalogue}_m{t}" if catalogue.endswith("_local") else catalogue
    def one(filename):
        items = json.loads((Path(results)/filename).read_text())
        matched = [row for row in items if row["fold"] == fold and row["seconds"] == seconds]
        if len(matched) != 1 or matched[0].get("catalogue", catalogue) != catalogue:
            raise ValueError(f"Missing or ambiguous parameter set in {filename}")
        return matched[0]
    guard = one(f"guard_prices_{tag}.json")
    anchor = one(f"anchor_fit_{catalogue}.json")
    sol = Solution(**{f.name: guard[f.name] for f in fields(Solution)})
    pars = {k: np.asarray(anchor["fit"][k], float) for k in ("mean", "scale", "coef")}
    for key, arr in pars.items():
        if arr.shape != (12 if key == "coef" else 11,) or not np.isfinite(arr).all():
            raise ValueError("Bad sign coefficients")
    if (pars["scale"] <= 0).any():
        raise ValueError("Bad normalization")
    return Decision(t, sol, SignFit(**pars), float(anchor["costs"]["0.25"]["price"]))
