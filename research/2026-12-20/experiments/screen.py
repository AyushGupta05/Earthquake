"""Exploratory controls for comparing actions from archived posterior vectors."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from experiments.replay import THRESHOLDS, DURATIONS, median

HEADS = ("mix", "mixgr", "eqgr", "mixdgr", "eqdgr")


def read(folder, heads=HEADS):
    return {h: np.load(folder / (h+"_identity.npy"), mmap_mode="r") for h in heads}


def quantiles(p, level=.5):
    f = np.cumsum(p, axis=-1, dtype="f8")
    z = f[..., -1] * level
    i = (f < z[..., None]).sum(axis=-1)
    top = np.take_along_axis(f, i[..., None], axis=-1)[..., 0]
    width = np.take_along_axis(p, i[..., None], axis=-1)[..., 0]
    return (-.55+.1*(i+1-np.clip((top-z)/np.maximum(width, 1.e-25), 0, 1))).astype("f4")


def actions(p, threshold):
    base = median(p["mix"])
    yield "mix", base
    peer = {k: median(v) for k, v in p.items() if k != "mix"}
    for k, v in peer.items():
        yield k, v
    members = {**peer, "mix": base}
    gap = np.maximum(threshold-base, 0)
    def raise_to(v):
        return base+np.minimum(gap, np.maximum(0, v-base))
    for k, v in peer.items():
        yield k+"_up0.5", raise_to((base+v)/2)
    for name, weights in {
            "flat": [1, 1, 1, 1, 1], "free": [1, 1, 0, 0, 0],
            "free_d": [1, 1, 0, 1, 0], "weak": [4, 4, 1, 1, 1],
            "dist": [1, 0, 0, 1, 1]}.items():
        q = sum(p[h].astype("f4") * w for h, w in zip(HEADS, weights) if w) / sum(weights)
        b = median(q)
        yield name+"_med", b
        yield name+"_point", sum(members[h]*w for h, w in zip(HEADS, weights)) / sum(weights)
        yield name+"_up", raise_to(b)
        yield name+"_up0.5", raise_to((b+base)/2)
        yield name+"_up47", raise_to(quantiles(q, .47))
        yield name+"_down", np.minimum(base, b)
        yield name+"_mean", q @ np.linspace(-.5, 9.5, 101, dtype="f4") / q.sum(2)
        yield name+"_sd05", b+.05*np.std(list(members.values()), axis=0)


def screen(folder, cat):
    T = THRESHOLDS[cat]
    with np.load(folder / "meta.npz") as data:
        y = data["mag"].astype(float)
    p = read(folder)
    out = {}
    for start in range(0, len(y), 16384):
        s = slice(start, min(len(y), start+16384))
        for key, a in actions({h: arr[s] for h, arr in p.items()}, T):
            if key not in out:
                out[key] = np.empty((len(y), 3), "f4")
            out[key][s] = a
    ref = np.abs(out["mix"] - y[:, None])
    tail = y >= T
    table = []
    for key, point in out.items():
        diff = np.abs(point-y[:, None])-ref
        table.append(dict(name=key, **{f"bulk{s}": v for s, v in zip(DURATIONS, diff.mean(0))},
                          **{f"tail{s}": v for s, v in zip(DURATIONS, diff[tail].mean(0))}))
    return pd.DataFrame(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogues", nargs="+", choices=THRESHOLDS)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--dest", type=Path, default=Path("results"))
    args = parser.parse_args()
    for cat in args.catalogues:
        table = screen(args.root / cat, cat)
        table.to_csv(args.dest / f"screen_{cat}.csv", index=False, float_format="%.9f")
        print(cat, table.set_index("name").round(5).to_string())
