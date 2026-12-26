"""P251. A single P248 decision from one station, without any older decision files."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments import grid_projection as method
from experiments import pool_projection as pp, probe, refit_grid as gr
from experiments import regret_replay as rr, shortfall_replay as sr
from experiments.decision import _check
from experiments.fresh_split import BUDGETS
from experiments.local_fit import build
from experiments.ordered_pool import readout
from experiments.projection import UniformBins
from experiments.replay import DURATIONS, THRESHOLDS, median, pmf
from experiments.replay_identity import file_id
from experiments.screen import HEADS
from experiments.spectral import descriptors
from experiments.station import check_input
from experiments.station_trees import Forest, pack


TARGETS = (method.PRIMARY, method.CHECK, "P248_plain", "P248_ordinary")
BASES = ("mix", "pool", "eqdgr")
FILES = ("common.py", "models.py", "../train_std_full.npy")


def inputs(heads, t, station, spectra):
    """One deadline. Do not ask for event IDs, source distance or magnitude."""
    raw = _check(heads, HEADS)
    m = np.mean([raw[k] for k in HEADS], axis=0, dtype=float)
    r, p = [median(v).astype(float) for v in (raw["mix"], m)]
    f = UniformBins(m)
    return f, r, p, probe.design(f, r, t, spectra, station)


@dataclass
class Decision:
    t: float
    tree: object
    plan: tuple
    grid: float
    scale: float
    coef: np.ndarray

    @classmethod
    def from_fit(cls, fit):
        scale, coef = fit.rules[method.PRIMARY]
        return cls(fit.t, fit.tree, fit.plan, fit.scale, scale, coef)

    def encode(self):
        return dict(tree=pack(self.tree), plan=self.plan, grid=self.grid,
                    scale=self.scale, coef=self.coef.tolist(), t=self.t)

    @classmethod
    def decode(cls, data, threshold):
        i, j, share = data["plan"]
        grid, scale, coef = data["grid"], data["scale"], np.asarray(data["coef"], float)
        if (not np.isfinite(threshold) or data["t"] != threshold
                or any(type(k) is not int or not -1 <= k < 2+len(rr.K) for k in (i, j))
                or not 0. <= share <= 1. or grid not in (0., 10., 100., 1000.)
                or not 0. < scale < np.inf or coef.shape != (12,)
                or not np.all((0. <= coef) & (coef <= 1.))):
            raise ValueError("Invalid P248 rule")
        tree = None if data["tree"] is None else Forest(data["tree"])
        return cls(threshold, tree, (i, j, share), grid, scale, coef)

    def predict(self, f, r, p, x):
        change = gr.infer(self.tree, x["P15"])
        _, q = sr.menu(f, r, p, self.t, change, "plain")
        h = readout(pp.swap(q), p, self.plan)
        a, m, b = method.points(p, q[:, 2], h, .25, self.grid)
        result = pp.value(a, m, b, self.scale, self.coef)
        return dict(P248=result, P248_quarter=a, P248_plain=h, P248_ordinary=q[:, 2],
                    mix=r, pool=p)


def state_names(scale):
    return {f"{head}_{seed}.pt" for head in HEADS for seed in BUDGETS[scale].seeds}


def validate(header, tag, scale, fold, run):
    if (tag not in THRESHOLDS or scale not in BUDGETS or type(fold) is not int
            or fold not in range(5) or header["version"] != 251
            or header["tag"] != tag or header["scale"] != scale or header["fold"] != fold
            or header["run"] != run or set(header["weights"]) != state_names(scale)
            or set(header["study"]) != set(FILES)
            or header["distance"] != ("3.4" if tag == "geofon" else "3.0")
            or set(header["rules"]) != set(map(str, DURATIONS))):
        raise ValueError("Wrong study, fold, model states or rules")
    mean, std = [torch.tensor(header[k], dtype=torch.float32) for k in ("mean", "std")]
    if (mean.ndim != 1 or not len(mean) or mean.shape != std.shape or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all() or torch.any(std <= 0.)):
        raise ValueError("Invalid station normalization")
    rules = {d:Decision.decode(header["rules"][str(d)], THRESHOLDS[tag]) for d in DURATIONS}
    return mean, std, rules


class GridStation:
    """Use trusted files from one fold. No decision cache or catalogue needed."""

    def __init__(self, study, folder, rule, tag, scale, fold, run):
        with gzip.open(rule, "rt") as handle:
            header = json.load(handle)
        self.mean, self.std, self.rules = validate(header, tag, scale, fold, run)
        study, folder = Path(study).resolve(), Path(folder)
        if any(file_id(study/k) != header["study"][k] for k in FILES):
            raise ValueError("Study or normalization mismatch")
        if any(file_id(folder/k) != header["weights"][k] for k in state_names(scale)):
            raise ValueError("Network mismatch")
        sys.path.insert(0, str(study))
        os.environ["TAILWORK_MAXLOGR"] = header["distance"]
        os.environ["TAILWORK_MAXMAG"] = "9.5"
        import common
        import models
        if (Path(common.__file__).resolve() != study/"common.py"
                or Path(models.__file__).resolve() != study/"models.py"
                or abs(float(models.R_CENTERS[-1])-float(header["distance"])) > 1.e-5):
            raise RuntimeError("Use a new process for this study and distance grid")
        self.amplitude = common.amplitude_features
        self.edges = torch.arange(-5, 97, dtype=torch.float32)/10.-.05
        self.bank = {}
        budget = BUDGETS[scale]
        for head in HEADS:
            self.bank[head] = []
            for seed in budget.seeds:
                net = build(head, len(self.mean), budget.width)
                path = folder/f"{head}_{seed}.pt"
                net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
                self.bank[head].append(net.eval())

    @torch.inference_mode()
    def forecast(self, wave, factors, station, seconds):
        """Three channels at 100 Hz, conversion factors and raw station vector."""
        x, f, s = check_input(wave, factors, station, len(self.mean), seconds)
        z = ((s-self.mean)/self.std).clamp(-10., 10.)[None]
        amp = self.amplitude(((x-x.mean(-1, keepdim=True))*f[:, None])[None])
        d = torch.tensor([DURATIONS.index(seconds)], dtype=torch.long)
        heads = {}
        for name, nets in self.bank.items():
            parts = [pmf([m], *amp, z, d, self.edges).numpy() for m in nets]
            heads[name] = np.mean(parts, axis=0, dtype=np.float32)
        signal = x.numpy()[None].astype(float)*f.numpy()[None, :, None]
        spectra = descriptors(signal, seconds).astype("f4")
        rule = self.rules[seconds]
        out = rule.predict(*inputs(heads, rule.t, s.numpy()[None], spectra))
        if not np.isfinite(list(out.values())).all():
            raise ArithmeticError("Invalid estimate")
        return {k:float(v[0]) for k, v in out.items()}
