"""P266. Split-matched boosting controls with training-only frequency weights."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.fresh_score import check
from experiments.fresh_split import prepare, metadata, THRESHOLDS
from experiments.local_fit import digest_array
from experiments.replay import DURATIONS
from experiments.replay_identity import file_id


DEST = Path("results/tree_reference")
MODELS = ("plain", "LDS", "DenseWeight")
ORIGINAL = "14d3d506f6b990b50dc23cc67c4d93319639229492778a67970efa35f3892201"


def historical(path, dest=DEST):
    if file_id(path) != ORIGINAL:
        raise ValueError("Unrecognized pilot control table")
    table = pd.read_csv(path, float_precision="round_trip")
    df = table[table.method.isin(MODELS)]
    if len(df) != 45:
        raise ValueError("Incomplete set of tree results")
    dest.mkdir(parents=True, exist_ok=True)
    df[["tag", "seconds", "method", "records", "high", "overall", "tail"]].to_csv(
        dest/"previous.csv", index=False, float_format="%.17g")


def weights(y, mode):
    y = np.asarray(y)
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all() or mode not in MODELS:
        raise ValueError("Invalid labels or weighting scheme")
    if mode == "plain" or y.min() == y.max():
        return np.ones(len(y))
    if mode == "LDS":
        ix = np.rint((y-y.min())*10).astype(int)
        freq = gaussian_filter1d(np.bincount(ix).astype(float), 2., radius=2, mode="constant")
        v = 1./np.sqrt(freq[ix])
    else:
        width = 1.06*np.std(y)*len(y)**(-.2)
        ix = np.rint((y-y.min())*1000).astype(int)
        mass = np.bincount(ix)
        grid = np.arange(1-len(mass), len(mass))*.001
        density = fftconvolve(mass, np.exp(-.5*(grid/width)**2), mode="same")[ix]
        v = np.maximum(1.-density/density.max(), 1.e-6)
    v /= v.mean()
    if not np.isfinite(v).all() or not (v > 0.).all():
        raise ArithmeticError("Invalid normalized training weights")
    return v


def features(folder, n):
    spec = np.load(folder/"spectra.npy", mmap_mode="r")
    with np.load(folder/"motion.npz") as z:
        np.testing.assert_array_equal(z["seconds"], DURATIONS)
        motion = z["x"]
    with np.load(folder/"meta.npz") as z:
        station = np.column_stack([z["static"], z["sta_lat"], z["sta_lon"]])
    if spec.shape != (n, 3, 32) or motion.shape != (n, 3, 22) or len(station) != n:
        raise ValueError("Incompatible waveform, motion or station features")
    for j, seconds in enumerate(DURATIONS):
        x = np.ascontiguousarray(np.column_stack([spec[:, j], motion[:, j], station]), dtype="f4")
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite features")
        yield j, seconds, x


def fit(x, labels, mode):
    """Use only observations in the neural training role."""
    if x.ndim != 2 or len(labels) != len(x) or not np.isfinite(x).all():
        raise ValueError("Expected complete training features")
    model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=31, learning_rate=.1,
                                          random_state=219, early_stopping=False)
    model.fit(x, labels, sample_weight=weights(labels, mode))
    return model


def predict(model, x, index):
    out = np.concatenate([model.predict(x[index[i:i+20000]]) for i in range(0, len(index), 20000)])
    if out.shape != index.shape or not np.isfinite(out).all():
        raise ValueError("Invalid tree forecasts")
    return out


def build(root, tag, dest=DEST):
    start = monotonic()
    y, fold, event, group = metadata(root/tag, tag)
    t = THRESHOLDS[tag]
    roles, _, _ = prepare(root, tag, "pilot")
    uid = check(root/"fresh"/"pilot"/tag, tag, "pilot", roles, root/tag)
    previous = pd.read_csv(dest/"previous.csv", float_precision="round_trip").set_index(
        ["tag", "seconds", "method"], verify_integrity=True)
    cache = root/"tree_reference"/tag
    cache.mkdir(parents=True, exist_ok=True)
    logs, checks = [], []
    for j, sec, x in features(root/tag, len(y)):
        served = {m:np.full(len(y), np.nan) for m in MODELS}
        for r in roles:
            if (not np.array_equal(r.test, np.flatnonzero(fold == r.testfold))
                    or not np.all(fold[r.panel] == r.calfold)
                    or any(np.intersect1d(ids[r.train], ids[r.output()]).size or
                           np.intersect1d(ids[r.panel], ids[r.test]).size for ids in (event, group))):
                raise ValueError("Training, calibration and test earthquakes must be disjoint")
            report = {}
            for mode in MODELS:
                model = fit(x[r.train], y[r.train], mode)
                cal = predict(model, x, r.panel)
                test = predict(model, x, r.test)
                served[mode][r.test] = test
                report[mode] = np.r_[cal, test]
            key = f"f{r.testfold}_s{sec}"
            save(cache, key, **report)
            logs.append(dict(catalogue=tag, fold=r.testfold, seconds=sec, run=uid,
                             train_n=len(r.train), cal_n=len(r.panel), test_n=len(r.test),
                             train_id=digest_array(r.train), cal_id=digest_array(r.panel),
                             test_id=digest_array(r.test), weight_id=digest_array(r.weights),
                             sha256=file_id(cache/(key+".npz"))))
            print(tag, sec, r.testfold, round(monotonic()-start, 1), flush=True)
        for mode, pred in served.items():
            orig = previous.loc[tag, sec, mode]
            loss = abs(pred-y)
            high = y >= t
            mae, tail = loss.mean(), loss[high].mean()
            diff = max(abs(mae-orig.overall), abs(tail-orig["tail"]))
            if (len(y) != orig.records or high.sum() != orig.high or not np.isfinite(loss).all()
                    or not diff <= 1.e-9):
                raise ArithmeticError(f"Unmatched prior metrics: {tag}, {sec}, {mode}, {diff}")
            checks.append(dict(catalogue=tag, seconds=sec, method=mode, mae=mae,
                               mae_high=tail, records=len(y), high=int(high.sum()), error=diff))
    for key, rows in (("forecasts", logs), ("checks", checks)):
        pd.DataFrame(rows).to_csv(dest/f"{tag}_{key}.csv", index=False, float_format="%.17g")


def read(root, tag, k, seconds, ix, te, w, digests):
    row = digests.loc[k, seconds]
    p = root/"tree_reference"/tag/f"f{k}_s{seconds}.npz"
    if (row["catalogue"] != tag or row["sha256"] != file_id(p) or row["cal_id"] != digest_array(ix)
            or row["test_id"] != digest_array(te) or row["weight_id"] != digest_array(w)):
        raise ValueError("Unmatched tree forecasts or roles")
    with np.load(p) as z:
        values = {k:z[k] for k in MODELS}
    if any(v.shape != (len(ix)+len(te),) or not np.isfinite(v).all() for v in values.values()):
        raise ValueError("Unexpected tree forecast counts")
    return {k:v[:len(ix)] for k, v in values.items()}, {k:v[len(ix):] for k, v in values.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--previous", type=Path, help="Optional original local benchmark table")
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    args = parser.parse_args()
    if args.previous:
        historical(args.previous)
    with threadpool_limits(limits=1):
        for name in args.tags:
            build(args.root, name)
