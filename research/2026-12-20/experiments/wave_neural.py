"""Matched direct neural predictors, frozen probes and the single fallback."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from experiments import wave_design as wd, wave_features as wf, wave_store as ws
from experiments import wave_network as net, wave_tokens as wt, wave_heads as wh
from experiments import wave_fit as fit
from experiments.local_fit import digest_array

B_MODES = ("positive", "signed")


def inputs(data, root, out, study):
    files = wf.sources(root, data.tag, study)
    views = tuple(ws.views(data, root, out, files, net.TIMES))
    if tuple(v.sec for v in views) != net.TIMES:
        raise ValueError("Inconsistent timing")
    site = views[0].legacy[:, 53:]
    tokens, sources, amplitude = [], [], []
    for v in views:
        np.testing.assert_array_equal(v.legacy[:, 53:], site)
        amplitude.append(v.legacy[:, 32])
        p = wf.path(out, data.tag, v.sec, "tokens")
        x, h = wf.checked(p, (len(data.y), v.sec*10, len(wt.NAMES)), files, wt.NAMES)
        tokens.append(x)
        sources.append(dict(**v.binding, tokens=h))
    source = net.Input(tuple(tokens), np.ascontiguousarray(site), np.column_stack(amplitude))
    return views, source, sources


def probe(v, s, z, y, threshold, path, iterations=None):
    """P labels train the readout on the independently fitted E representation."""
    if z.shape != (len(s.p)+len(s.t), 35) or y.shape != s.p.shape:
        raise ValueError("Wrong frozen probe design")
    x = np.column_stack((v.features(s.p), z[:len(s.p)]))

    def test_batches():
        for start in range(0, len(s.t), 16384):
            ids = s.t[start:start+16384]
            k = start+len(s.p)
            yield np.column_stack((v.features(ids), z[k:k+len(ids)]))

    preds, log = wh.readout(x, y, s.weight, threshold, test_batches(), path,
                            names=("pilot",), iterations=iterations)
    return dict(direct=z[len(s.p):, 0].astype(float), probe=preds["pilot"]), log


def b_features(models, source, s, j):
    """Predict each E row from its own out-of-part model, average on P and T."""
    if len(models) != 3 or not np.array_equal(np.unique(s.block), np.arange(3)):
        raise ValueError("Missing fold")
    fit_values = np.empty((len(s.e), 4), dtype="f4")
    ids = np.r_[s.p, s.t]
    rest = np.zeros((len(ids), 4), dtype=float)
    for k, model in enumerate(models):
        use = s.block == k
        fit_values[use] = model.predict(source, s.e[use], j)
        rest += model.predict(source, ids, j)
    z = np.vstack((fit_values, (rest/3).astype("f4")))
    if not np.isfinite(z).all() or (np.diff(z[:, :3], axis=1) < 0.).any():
        raise ArithmeticError("Invalid neural readout features")
    return z


def train_models(data, s, source, arm, path):
    if arm in wd.ARMS:
        groups = wd.groups(data, s.e, 2, s.seed+30)
        models = [net.train(source, s.e, data.y[s.e], s.seed+60, "paired_loss", groups, arm)]
        logs = dict(groups=groups.audit(data.event), paired=digest_array(groups.ids(arm)))
    elif arm in B_MODES:
        models = []
        logs = {}
        for k in range(3):
            ids = s.e[s.block != k]
            models.append(net.train(source, ids, data.y[ids], s.seed+70+k, arm))
    else:
        raise ValueError("Unknown network")
    for i, model in enumerate(models):
        p = path / f"model_{i}.pt"
        model.save(p)
        restored = net.Trained.restore(p)
        for j in range(3):
            ids = s.e[:32]
            np.testing.assert_array_equal(model.predict(source, ids, j), restored.predict(source, ids, j))
    logs["trace"] = [m.trace for m in models]
    return models, logs


def run_arm(data, s, f, source, views, files, out, arm):
    """One training job for all deadlines. Independent per-prefix inference."""
    code = ws.signature(("wave_fit", "wave_network", "wave_neural"))
    fallback = arm in B_MODES
    kind = "B_" if fallback else "N_"
    lane = kind + "fit_" + arm
    path = ws.location(out, data.tag, f, 1, lane)
    train_id = ws.identity(data, f, views[0], s, lane, code)
    train_id.update(inputs=files, torch=str(torch.__version__))
    done = ws.start_run(path, train_id)
    count = 3 if fallback else 1
    if done is None:
        start = monotonic()
        models, logs = train_models(data, s, source, arm, path)
        losses = np.asarray([t["losses"] for t in logs["trace"]])
        _, record = fit.finish(path, train_id, dict(losses=losses), logs, start)
    else:
        _, record = done
        models = [net.Trained.restore(path / f"model_{k}.pt") for k in range(count)]
    for j, v in enumerate(views):
        lane = kind+arm
        dest = ws.location(out, data.tag, f, v.sec, lane)
        settings = ws.identity(data, f, v, s, lane, code)
        settings.update(fit=ws.pin(record))
        if ws.start_run(dest, settings) is not None:
            continue
        start = monotonic()
        if not fallback:
            z = models[0].predict(source, np.r_[s.p, s.t], j)
            pred, log = probe(v, s, z, data.y[s.p], data.threshold, dest)
        else:
            z = b_features(models, source, s, j)
            x, batches = fit.arrays(v, s, "F", z)
            pred, log = wh.readout(x, data.y[s.train], s.weights, data.threshold, batches, dest)
            pred["direct"] = z[len(s.train):, 1].astype(float)
            log.update(min_slope=float(z[:, 3].min()), max_slope=float(z[:, 3].max()),
                       negative_slope=int(np.sum(z[:, 3] < 0.)))
        log["z"] = digest_array(z)
        if any(a.shape != s.t.shape for a in pred.values()):
            raise ArithmeticError("Outer-test shape mismatch")
        fit.finish(dest, settings, pred, log, start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=wd.SPLITS)
    parser.add_argument("--stage", required=True, choices=("paired", "fallback"))
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--study", type=Path, default=Path("../../tailrisk"))
    parser.add_argument("--root", type=Path, default=wf.ROOT)
    parser.add_argument("--out", type=Path, default=wf.OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = wd.dataset(args.root, args.tag)
    views, source, files = inputs(data, args.root, args.out, args.study)
    for f in args.folds:
        s = wd.sample(data, f, "full")
        for arm in (wd.ARMS if args.stage == "paired" else B_MODES):
            run_arm(data, s, f, source, views, files, args.out, arm)


if __name__ == "__main__":
    main()
