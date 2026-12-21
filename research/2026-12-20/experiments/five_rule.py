"""P93. Five distinct networks, with one common free member in two triplets."""
from dataclasses import dataclass

import numpy as np

from experiments.cut_game import solve
from experiments.cut_mixture import Mixture
from experiments.cut_residual import excess
from experiments.prox_risk import norm_group
from experiments.proximal import HIGH, LOW, pairs, vectors


MODES = ("P93", "corrected", "scalar", "oriented", "no_charge", "all_only")


def guard(x, r, t):
    """Project to decisions with no possible increase in MAE for any y >= t."""
    x, r = pairs(x, r)
    if not LOW < t < HIGH:
        raise ValueError("Expected interior threshold")
    # A reflected endpoint can round up. Move one ulp inward in that case.
    top = 2.*t-r
    top = np.where(top-t > t-r, np.nextafter(top, r), top)
    return np.clip(x, r, np.maximum(r, top))


@dataclass
class Pair:
    threshold: float
    rules: dict

    def __post_init__(self):
        if (not LOW < self.threshold < HIGH or set(self.rules) != set(MODES)
                or any(not isinstance(m, Mixture) for m in self.rules.values())):
            raise ValueError("Expected the full overlapping-pair comparison")

    @classmethod
    def restore(cls, cfg):
        if cfg["version"] != 93:
            raise ValueError("Different rule version")
        return cls(cfg["threshold"], {key: Mixture.restore(obj) for key, obj in cfg["rules"].items()})

    def export(self):
        return dict(version=93, threshold=self.threshold,
                    rules={key: rule.export() for key, rule in self.rules.items()})

    def predict(self, m, u, v):
        m, v = pairs(m, v)
        u, _ = pairs(u, m)
        mid = (m+v)*.5
        out = {key: rule.predict(u if key == "corrected" else m, v)
               for key, rule in self.rules.items()}
        out.update(midpoint=mid, corrected_midpoint=(u+v)*.5, quarter=m+.25*(v-m),
                   three_quarters=m+.75*(v-m), thirds=(m+u+v)/3.,
                   damped=(out["P93"]+mid)*.5, protected=guard(out["P93"], m, self.threshold))
        return out


def fit(m, u, v, y, w, seq, t):
    m, v = pairs(m, v)
    u, _ = pairs(u, m)
    y, w, _ = vectors(y, w, m)
    if (not LOW < t < HIGH or np.shape(seq) != m.shape or not len(w)
            or w.min() <= 0. or not np.isfinite(w.sum())):
        raise ValueError("Missing or unaligned forecast panel")
    high = y >= t
    blocks = np.unique(seq, return_inverse=True)[1]
    rules, records = {}, []
    for name in MODES:
        start = u if name == "corrected" else m
        move = abs(v-start)*w
        charge = 0.
        if name not in ("all_only", "no_charge") and move.sum() > 0.:
            charge = min(.05, norm_group(move, blocks)/move.sum())
        weights = w[None, :] if name == "all_only" else np.stack((w, w*high))
        family = name if name in ("scalar", "oriented") else "full"
        sol = solve(start, v, y, weights, steps=4, penalty=charge, family=family,
                    tolerance=.0001, iterations=64)
        rules[name] = sol.model
        q = sol.model.predict(start, v)
        records.append(dict(method=name, n=len(y), high=int(high.sum()), groups=blocks.max()+1,
                       high_groups=len(np.unique(blocks[high])), penalty=charge,
                       upper=sol.value, lower=sol.lower, gap=sol.gap, converged=sol.converged,
                       steps=sol.iterations, support=len(sol.model.weights),
                       d_all=excess(q, start, y, w), d_high=excess(q, start, y, w*high),
                       d_mix=excess(q, m, y, w), d_mix_high=excess(q, m, y, w*high),
                       movement=float(np.average(abs(q-start), weights=w))))
    return Pair(t, rules), records
