"""P276. The P248 and P264 actions with a specified cutoff feature in fit and serving."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments import grid_model as gm, grid_projection as gp, survival_tree as sv
from experiments import step_run as sr, step_station as ss
from experiments.station_trees import Forest


MODES = ("old", "direct", "resolved", "omit")
POINTS = (*gm.TARGETS, *ss.RULES)
PRIMARY = "omit_P248_quarter"
METHODS = tuple(f"{m}_{v}" for m in MODES for v in POINTS)


def modified(inputs, mode, threshold):
    """Do not mutate designs shared by other controls."""
    law, ref, pool, features = inputs
    if mode == "old":
        return inputs
    if mode not in MODES:
        raise ValueError("Unspecified feature")
    design = features["P15"].copy()
    design[:, sv.COL] = sv.encode(sv.upper(law, threshold), mode)
    return law, ref, pool, {"P15":design}


def fit(inputs, y, events, seq, w, threshold):
    """Only calibration outcomes and identifiers can enter any of the four fits."""
    codes, logs = {}, []
    for mode in MODES:
        source = modified(inputs, mode, threshold)
        law, ref, pool, data = source
        policy = gp.fit(law, ref, pool, y, threshold, w, seq, data)
        decision = gm.Decision.from_fit(policy).encode()
        values, detail = sr.train(source, decision, y, events, seq, w, threshold)
        codes[mode] = dict(decision=decision, alpha=values)
        i, j, beta = decision["plan"]
        logs.extend(dict(feature=mode, first=i, second=j, share=beta, **row) for row in detail)
    return codes, logs


@dataclass
class Bundle:
    t: float
    models: dict
    steps: dict

    @classmethod
    def decode(cls, packed, t, fast=False):
        if set(packed) != set(MODES):
            raise ValueError("Missing or repeated survival variant")
        models, steps = {}, {}
        for key in MODES:
            model = gm.Decision.decode(packed[key]["decision"], t)
            if model.tree is not None:
                if key == "omit" and np.any(model.tree.nodes[:, 0] == sv.COL):
                    raise ArithmeticError("A constant cutoff feature produced a split")
                if fast:
                    model.tree = Forest(packed[key]["decision"]["tree"], accelerate=True)
            alpha = packed[key]["alpha"]
            if set(alpha) != set(ss.RULES) or not all(0. <= a <= 1. for a in alpha.values()):
                raise ValueError("Invalid scalar step")
            models[key], steps[key] = model, alpha
        return cls(t, models, steps)

    def predict(self, f, ref, pool, x):
        source = f, ref, pool, x
        points = {"mix":ref, "pool":pool}
        for mode in MODES:
            result = self.models[mode].predict(*modified(source, mode, self.t))
            b, h = result[ss.START], result[ss.PROPOSAL]
            for key, a in self.steps[mode].items():
                result[key] = b+a*(h-b)
            for key in POINTS:
                points[mode+"_"+key] = result[key]
        if not np.isfinite(list(points.values())).all():
            raise ArithmeticError("Invalid decision")
        return points
