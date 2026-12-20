"""Development-only screening of the analytical scalarized decisions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.dominance import Dominance
from experiments.metrics import metadata, worst
from experiments.projection import UniformBins, prior_from_train
from experiments.replay import THRESHOLDS, DURATIONS, median
from experiments.screen import read


def run(cat, folder):
    y, fold, ev, group = metadata(folder, cat)
    t = THRESHOLDS[cat]
    p = read(folder)
    prior = prior_from_train(y, fold, t)
    ref = median(p["mix"]).astype(float)
    tail = y >= t
    errors = np.abs(ref-y[:, None])
    out, upper, upper_tail = {}, {}, {}
    for i in range(0, len(y), 8192):
        s = slice(i, i+8192)
        cdf = UniformBins(np.mean([v[s].reshape(-1, 101) for v in p.values()], axis=0, dtype=float))
        for rho in [1/.88, 1.25]:
            rule = Dominance(cdf, ref[s].ravel(), t, rho)
            for k in [0, .05, .1, .15, .2, .3, .5]:
                name = f"rho{rho:.3f}_k{k}"
                if name not in out:
                    out[name] = np.empty_like(ref)
                    upper[name] = np.zeros(3)
                    upper_tail[name] = np.zeros(3)
                a = rule.action(k/np.sqrt(prior[s].repeat(3)), protect=True)
                out[name][s] = a.reshape(-1, 3)
                b, high = rule.costs(a)
                upper[name] += b.reshape(-1, 3).sum(0)
                upper_tail[name] += high.reshape(-1, 3).sum(0)
    summary = []
    for name, x in out.items():
        err = np.abs(x-y[:, None])
        d = err-errors
        if (d[tail] > 1.e-9).any():
            raise ValueError("A tail event got worse")
        summary.append(dict(method=name, **{f"{m}{s}": value for m, values in [
            ("mean", d.mean(0)), ("tail", d[tail].mean(0)), ("cost", upper[name]/len(y)),
            ("weighted_tail_cost", upper_tail[name]/len(y)),
            ("cvar95", [worst(err[:, j])-worst(errors[:, j]) for j in range(3)])]
                        for s, value in zip(DURATIONS, values)}))
    return pd.DataFrame(summary).set_index("method")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogues", nargs="+", choices=["geofon", "chile"])
    args = parser.parse_args()
    for cat in args.catalogues:
        table = run(cat, Path(".cache") / cat)
        table.to_csv(f"results/price_screen_{cat}.csv", float_format="%.10f")
        print(cat, table.iloc[:, :9].round(5).to_string())
