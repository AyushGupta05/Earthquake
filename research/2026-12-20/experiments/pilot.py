"""Pilot comparison for the two development catalogues."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.screen import HEADS, read
from experiments.replay import THRESHOLDS, median
from experiments.projection import prior_from_train, pooled_projection, preserve_alert


def predictions(folder, cat):
    with np.load(folder / "meta.npz") as data:
        y, fold = data["mag"].astype(float), data["fold"]
    p = read(folder)
    t = THRESHOLDS[cat]
    prior = prior_from_train(y, fold, t)
    outputs = {}
    for start in range(0, len(y), 8000):
        sl = slice(start, start+8000)
        base = median(p["mix"][sl])
        data = [p[h][sl].reshape(-1, 101) for h in HEADS]
        values = {"mix": base}
        for e in [0., .03, .06]:
            a, prob = pooled_projection(base.ravel(), data, t, prior[sl].repeat(3), e)
            v = a.point.reshape(-1, 3)
            if (a.bound > 1e-8).any():
                raise ValueError("Risk bound")
            values[f"project_{e}"] = v
            values[f"preserve_{e}"] = preserve_alert(base, v)
            values[f"min_{e}"] = a.minimum.reshape(-1, 3)
        for k, x in values.items():
            if k not in outputs:
                outputs[k] = np.empty((len(y), 3), float)
            outputs[k][sl] = x
    return outputs, y, t


def report(outputs, y, threshold):
    base = outputs["mix"]
    base_err = np.abs(base-y[:, None])
    tail = y >= threshold
    def worst(err):
        n = int(np.ceil(.05*len(err)))
        return np.partition(err, -n, axis=0)[-n:].mean(0)
    wc = worst(base_err)
    rows = []
    for k, x in outputs.items():
        err = np.abs(x-y[:, None])
        d = err-base_err
        if d[tail].max() > 1e-7:
            raise ValueError("Tail dominance failed")
        q = y < 3.5
        fp = ((x[q] >= 3.95).mean(0)-(base[q] >= 3.95).mean(0))*10000
        rows.append({"name": k, **{f"{name}{s}": float(a) for name, z in [
            ("overall", d.mean(0)), ("tail", d[tail].mean(0)), ("cvar95", worst(err)-wc),
            ("add_fp4_per10k", fp)] for s, a in zip([1, 3, 5], z)}})
    return pd.DataFrame(rows).set_index("name")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogues", nargs="+", choices=["geofon", "chile"])
    args = parser.parse_args()
    for cat in args.catalogues:
        table = report(*predictions(Path(".cache") / cat, cat))
        table.to_csv(f"results/pilot_{cat}.csv", float_format="%.9f")
        print(cat, table.round(6).to_string())
