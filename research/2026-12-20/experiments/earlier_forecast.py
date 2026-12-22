"""P252. Apply frozen P142 networks and P248 rules to an earlier regional period."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments import earlier_windows as w, grid_model as grid, grid_projection as method
from experiments import mla_fit as us
from experiments.cost_audit import save
from experiments.earlier_data import verified
from experiments.fresh_fit import write
from experiments.fresh_score import masses
from experiments.knet_fit import blocks, configure
from experiments.local_fit import build
from experiments.mla_complete import EXTRA, MODEL
from experiments.replay import DURATIONS, median, pmf
from experiments.replay_identity import file_id
from experiments.screen import HEADS
from experiments.spectral import descriptors


NAMES = (*grid.TARGETS, *grid.BASES, "free15")


def design(raw, static, bank, d):
    return grid.inputs({k:bank[k] for k in HEADS}, us.T, static,
                       descriptors(raw.astype(float), d).astype("f4"))


def refit(path, meta, role, bank, expected):
    """All labeled rows passed to the estimator belong to P142 calibration."""
    n, ix = len(role.panel), role.panel
    inputs = {}
    compare = np.random.default_rng(252).choice(len(role.test), 512, replace=False)
    y, group = (meta[k][ix] for k in ("mag", "cluster"))
    for j, d in enumerate(DURATIONS):
        raw = np.load(path/f"prefix{d}.npy", mmap_mode="r")
        f, r, p, x = design(raw[ix], meta["static"][ix], {k:bank[k][:n, j] for k in HEADS}, d)
        policy = method.fit(f, r, p, y, us.T, role.weights, group, x)
        rule = grid.Decision.from_fit(policy)
        te = role.test[compare]
        replay = design(raw[te], meta["static"][te],
                        {k:bank[k][n+compare, j] for k in HEADS}, d)
        here = rule.predict(*replay)
        diffs = {}
        for k in (method.PRIMARY, method.CHECK):
            target = expected[k][compare, j]
            if not np.isfinite([target, here[k]]).all():
                raise ArithmeticError("Nonfinite earlier policy")
            np.testing.assert_allclose(here[k], target, rtol=0., atol=1.e-9)
            diffs[k] = float(np.max(abs(here[k]-target)))
        inputs[d] = rule, diffs
    return inputs


def network_bank(folder, static, device):
    """Load only after the original training identity and all state hashes pass."""
    result = {}
    for label in (*HEADS, "free15"):
        name = "mix" if label == "free15" else label
        seeds = us.BUDGET.more if label == "free15" else us.BUDGET.seeds
        result[label] = []
        for seed in seeds:
            model = build(name, static.shape[1], us.BUDGET.width)
            path = folder/f"{name}_{seed}.pt"
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            result[label].append(model.eval().to(device))
    return result


@torch.inference_mode()
def forecast(x, static, d, device, nets, center, spread, amplitude, *, batch=1024):
    """Just one waveform prefix per row. Return all six probability arrays."""
    if (d not in DURATIONS or not len(x) or x.shape != (len(x), 3, d*100)
            or x.dtype != np.float32 or static.shape != (len(x), len(center))
            or not np.isfinite(static).all() or not np.isfinite(x).all() or batch < 1
            or set(nets) != {*HEADS, "free15"}):
        raise ValueError("Invalid prefix, station metadata or network collection")
    outputs = {k:np.empty((len(x), 101), "f4") for k in nets}
    edges = torch.arange(-5, 97, dtype=torch.float32, device=device)/10.-.05
    sta = ((torch.tensor(static, dtype=torch.float32)-center)/spread).clamp(-10., 10.)
    for begin in range(0, len(x), batch):
        sl = slice(begin, begin+batch)
        params = tuple(v.to(device) for v in blocks(x[sl], d, amplitude))
        ids = torch.full((len(x[sl]),), DURATIONS.index(d), dtype=torch.long, device=device)
        z = sta[sl].to(device)
        for label in (*HEADS, "free15"):
            models = nets[label]
            if label == "free15":
                count = len(nets["mix"])
                out = outputs["mix"][sl]*count
            else:
                count = 0
                out = np.zeros_like(outputs[label][sl])
            for net in models:
                out += pmf([net], *params, z, ids, edges).cpu().numpy()
                count += 1
            outputs[label][sl] = out/count
    return outputs


def measure_signals(rule, raw, static, probabilities, d):
    parts = []
    for i in range(0, len(raw), 8192):
        sl = slice(i, i+8192)
        panel = {k:v[sl] for k, v in probabilities.items()}
        result = rule.predict(*design(raw[sl], static[sl], panel, d))
        for k in ("eqdgr", "free15"):
            result[k] = median(panel[k]).astype(float)
        parts.append(result)
    return {k:np.concatenate([p[k] for p in parts]) for k in NAMES}


def run(root, prior, public, study, device, check_only):
    configure(study)
    from common import amplitude_features
    model = prior/MODEL.name
    path = model/us.SPLIT/"fold0"
    uid, meta, role = us.check(model, study, EXTRA)
    original, weights = masses(path, uid, us.BUDGET, role, True)
    if len(weights) != 27:
        raise ValueError("Incomplete matched bank")
    static = meta["static"]
    later = torch.tensor(static[role.train], dtype=torch.float32)
    mean, spread = later.mean(0), later.std(0).clamp_min(.001)
    nets = network_bank(path, static, device)
    previous = prior/method.FOLDER/"uncapped"/us.TAG/"predictions.npz"
    with np.load(previous) as earlier:
        policy = refit(model/"data", meta, role, original, earlier)
    info = dict(protocol=252, trained=uid, device=device, policy=file_id(previous),
                forecast=file_id(Path(__file__)), replay={})
    def apply(raw, stations, seconds):
        return forecast(raw, stations, seconds, device, nets, mean, spread, amplitude_features)
    # Repeat the original batch shape for the first neural output block.
    ix = role.output()[:1024]
    for j, d in enumerate(DURATIONS):
        old = np.load(model/"data"/f"prefix{d}.npy", mmap_mode="r")[ix]
        result = apply(old, static[ix], d)
        error = max(float(np.max(abs(z-original[k][:len(ix), j]))) for k, z in result.items())
        if not np.isfinite(error) or error > 2.e-5:
            raise ArithmeticError(f"Inconsistent model replay, max probability error {error}")
        info["replay"][str(d)] = dict(mass=error, **policy[d][1])
        print(d, info["replay"][str(d)], flush=True)
    if check_only:
        return
    data = verified(root, public)
    sta = data["static"]
    info.update(cohort=file_id(public/"inputs.json"), n=len(sta))
    parts = []
    for d in DURATIONS:
        x = np.load(root/"data"/f"prefix{d}.npy", mmap_mode="r")
        bank = apply(x, sta, d)
        parts.append(measure_signals(policy[d][0], x, sta, bank, d))
        print(d, len(x), "issued", flush=True)
        del bank
    points = {k:np.column_stack([z[k] for z in parts]) for k in NAMES}
    if any(a.shape != (len(sta), 3) or not np.isfinite(a).all() for a in points.values()):
        raise ArithmeticError("Invalid estimates")
    save(root, "issued", **points)
    info["estimates"] = file_id(root/"issued.npz")
    write(root/"issued.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=w.ROOT)
    p.add_argument("--prior", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=w.PUBLIC)
    p.add_argument("--study", type=Path, default=Path("../../tailrisk"))
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(a.root, a.prior, a.dest, a.study, a.device, a.check_only)
