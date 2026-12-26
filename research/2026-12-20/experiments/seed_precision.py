"""P112. Diagnose batch versus CPU differences and integrate selected tree features."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import decision, keys
from experiments.coverage_audit import study_sample
from experiments.five_panel import check_run
from experiments.fresh_fit import read
from experiments.ledger import context
from experiments.matched_rule import inputs
from experiments.paired_seeds import arguments, existing, parent
from experiments.peer import motion
from experiments.prefix_check import provider
from experiments.probe import design, warp
from experiments.projection import UniformBins
from experiments.replay import DURATIONS, median, pmf
from experiments.seed_station import Station
from experiments.spectral import descriptors
from experiments.station_export import raw_features
from experiments.three_station import checkout
from experiments.triplet_run import verify
from experiments.weak_motion import describe


def tree_mean(forest, row, radius):
    """Expected additive-tree response on the closed box. Zero width is a point."""
    x, h = np.asarray(row, float), np.asarray(radius, float)
    if (x.shape != (forest.k,) or h.shape != x.shape or (h < 0.).any()
            or not np.isfinite([x-h, x+h]).all()):
        raise ValueError("One finite perturbation per input")
    lo, hi = x-h, x+h

    def integrate(node):
        while True:
            j, cut, left, right = forest.table[node]
            if j < 0:
                return cut
            if hi[j] <= cut:
                node = left
            elif lo[j] >= cut:
                # Equality for a point was taken by the preceding branch.
                node = right
            else:
                a, b = lo[j], hi[j]
                rate = (cut-a)/(b-a)
                hi[j] = cut
                low = integrate(left)
                hi[j], lo[j] = b, cut
                high = integrate(right)
                lo[j] = a
                return rate*low+(1.-rate)*high

    total = forest.base
    for i in forest.root:
        total += integrate(i)
    return total


def radii(x):
    if x.ndim != 1 or len(x) < 11:
        raise ValueError("Expected eleven posterior features")
    h = np.zeros_like(x, dtype=float)
    h[:9] = 1.e-5*np.maximum(1., abs(x[:9]))
    h[9:11] = .001
    return h


def divergence(forest, left, right):
    """Count the first changed split in each tree."""
    changed = []
    if forest is not None:
        for node in forest.root:
            while True:
                j, split, l, r = forest.table[node]
                if j < 0:
                    break
                if (left[j] <= split) != (right[j] <= split):
                    changed.append(j)
                    break
                node = l if left[j] <= split else r
    return changed


def selected(logs, k, n):
    q = logs[logs.fold == k]
    count = q.groupby("seconds").size()
    if (set(count.index) != set(DURATIONS) or count.nunique() != 1 or count.max() > n
            or not np.isfinite(q.ABE).all() or (q.ABE < 0.).any()):
        raise ValueError("Unknown single-record sample")
    panel = np.random.default_rng(20169+k).choice(n, int(count.iloc[0]), replace=False)
    for j, d in enumerate(DURATIONS):
        entries = q[q.seconds == d]
        r = int(np.argmax(entries.ABE.to_numpy()))
        yield j, d, int(panel[r]), float(entries.ABE.iloc[r])


@torch.inference_mode()
def mass(nets, op, wave, factors, st, j, device, scale):
    x = torch.from_numpy(wave).float()
    pulse = (x-x.mean(-1, keepdim=True))*factors[:, :, None]
    if scale == "archive":
        pulse = pulse.to(device)
    channels = [v.to(device) for v in op.amplitude(pulse)]
    z = ((st-op.mean)/op.std).clamp(-10., 10.).to(device)
    d = torch.full((len(x),), j, dtype=torch.long, device=device)
    edges = torch.arange(-5, 97, dtype=torch.float32, device=device)/10.-.05
    return {key: pmf([net], *channels, z, d, edges).cpu().numpy() for key, net in nets.items()}


def diagnostics(rule, d, hist, static, spec, pulse, place):
    p, r, _ = inputs("ABE", hist)
    r = r.astype(float)
    ep = rule.epochs[d]
    out = ep.estimate(p, r, static, spec, pulse, place, rule.g, True)
    f = UniformBins(p)
    x = design(f, r, ep.t, spec, static)["P15"][0]
    if ep.tree is None:
        raw, smooth = 0., 0.
    else:
        raw = ep.tree.predict(x[None])[0]
        np.testing.assert_allclose(raw, tree_mean(ep.tree, x, 0.*x), atol=1.e-14, rtol=0.)
        smooth = tree_mean(ep.tree, x, radii(x))

    def predict(coef):
        v = decision(warp(f, [.5*np.clip(coef, -1., 1.)]), r, ep.t, ep.choice)
        return float((out["P58_anchor"]+rule.g*(v-out["P58_anchor"]))[0])

    y = predict(raw)
    np.testing.assert_allclose(y, out["P58"][0], atol=1.e-12, rtol=0.)
    return dict(action=y, pool=float(median(p)[0]), anchor=float(out["P58_anchor"][0]),
                tilt=float(out["P58_tilt"][0]), reference=float(r[0]),
                tree=raw, smoothed_tree=smooth, smoothed=predict(smooth),
                smoothing_cost=abs(predict(smooth)-y)), x, predict


def run(a):
    tag, scale = a.tag, a.scale
    base, original = a.root/tag, a.out/scale/tag
    cfg = read(original/"run.json")
    a.batch, a.device = cfg["batch"], cfg["device"]
    ctx = context(tag, a.root)
    roles, uid, rid = check_run(a, ctx, cfg)
    checkout(a.study, tag, scale, cfg["network_files"])
    raw = raw_features(base)
    spectra, static = study_sample(tag, a.root, ctx)
    motion_features, acc = motion(base, len(static))
    load = provider(base, tag, a.study.resolve(), False)
    with np.load(base/"meta.npz") as z:
        sites = keys(ctx["station"], z["family"])
        factor = torch.from_numpy(z["phys_factor"].astype("f4"))
    path = a.dest/scale
    entries = pd.read_csv(path/f"{tag}_station.csv", float_precision="round_trip")
    if (set(entries.fold) != set(range(5)) or not (entries.catalogue == tag).all()
            or not (entries.scale == scale).all()):
        raise ValueError("Unknown deployment results")
    logs = []
    for role in roles:
        k = role.testfold
        verify(original/f"fold{k}", rid, k)
        folder = a.root/"seeds"/scale/tag/f"fold{k}"
        points, info = existing(folder, role, *parent(a, role, uid, rid))
        header = read(folder/"station.json")
        if info["models"]["012"]["sha256"] != header["policy"]:
            raise ValueError("Different single station fit")
        op = Station(a.study, a.weights if scale == "archive" else a.fresh, folder, tag, scale, k)
        batch_nets = {key: copy.deepcopy(net).to(a.device) for key, net in op.nets.items()}
        rows = role.output()
        for j, d, pos, gap in selected(entries, k, len(role.test)):
            idx = len(role.panel)+pos
            start = idx//a.batch*a.batch
            ix = rows[start:start+a.batch]
            i = role.test[pos]
            if ix[idx-start] != i:
                raise ValueError("Mismatched replay case")
            batch = mass(batch_nets, op, load(ix, d), factor[ix], raw[ix], j, a.device, scale)
            sub = {key: arr[[idx-start]] for key, arr in batch.items()}
            wave = load(np.array([i]), d)
            one = mass(op.nets, op, wave, factor[[i]], raw[[i]], j, "cpu", scale)
            sig = wave.astype("f4").astype(float)*factor[[i]].numpy()[:, :, None]
            spec = descriptors(sig, d).astype("f4")
            pulse = describe(sig, np.array([acc[i]])).astype("f4")
            place = sites[[i]]
            b, xb, fb = diagnostics(op.policy, d, sub, static[[i]], spectra[[i], j],
                                    motion_features[[i], j], place)
            c, xc, fc = diagnostics(op.policy, d, one, raw[[i]].numpy(), spec, pulse, place)
            np.testing.assert_allclose(b["action"], points["S012"][pos, j], atol=1.e-10, rtol=0.)
            delta = {name: abs(b[name]-c[name]) for name in b if name != "smoothing_cost"}
            np.testing.assert_allclose(delta["action"], gap, atol=1.e-10, rtol=0.)
            flips = divergence(op.policy.epochs[d].tree, xb, xc)
            logs.append(dict(catalogue=tag, scale=scale, fold=k, seconds=d, **delta,
                             member=max(abs(sub[key]-one[key]).max() for key in sub),
                             static_feature=abs(xb[11:]-xc[11:]).max(),
                             core_feature=abs(xb[:11]-xc[:11]).max(), divergent_trees=len(flips),
                             posterior_flips=sum(z < 11 for z in flips),
                             phase_flips=sum(z in (9, 10) for z in flips),
                             hold_cpu=abs(fb(c["tree"])-c["action"]),
                             hold_batch=abs(fc(b["tree"])-b["action"]),
                             smooth_change=max(b["smoothing_cost"], c["smoothing_cost"])))
        print(tag, scale, k, "checked", flush=True)
    frame = pd.DataFrame(logs)
    print(frame.groupby("seconds")[["action", "smoothed", "hold_cpu", "hold_batch",
                                    "divergent_trees", "smooth_change"]].max().to_string())
    frame.to_csv(path/f"{tag}_precision.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--dest", type=Path, default=Path("results/seeds"))
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(p.parse_args())
