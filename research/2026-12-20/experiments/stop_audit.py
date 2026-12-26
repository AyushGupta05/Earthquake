"""Model risk diagnostic for the price fixed without held-out outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.confirm import RHO
from experiments.dominance import Dominance
from experiments.metrics import metadata, table_for
from experiments.pricing import choose
from experiments.projection import UniformBins
from experiments.replay import THRESHOLDS, DURATIONS
from experiments.stoploss import error_band, maximum, contract


def audit(folder, cat, dest):
    y, fold, ev, group = metadata(folder, cat)
    t = THRESHOLDS[cat]
    ks = pd.read_csv(dest/f"prices_{cat}.csv").pivot(index="fold", columns="seconds", values="price")
    rows = []
    factors = np.ones((5, 3))
    for f in range(5):
        with np.load(folder/"pricing"/f"panel{f}.npz") as panel:
            p, r, w, ix = (panel[k] for k in ("p", "r", "weight", "ix"))
        if (fold[ix] == f).any():
            raise ValueError("Invalid training panel")
        for j, sec in enumerate(DURATIONS):
            rule = Dominance(UniformBins(p[:, j]), r[:, j], t, RHO)
            a = choose(rule, ks.loc[f, sec])
            band = error_band(rule, w, .95, .99)
            result = maximum(rule, a, w, *band)
            factors[f, j] = s = contract(rule, a, w, band)
            revised = rule.r+s*(a-rule.r)
            after = maximum(rule, revised, w, *band)
            if after.value > 1.e-11:
                raise ArithmeticError("Stop-loss constraint violated")
            rows.append(dict(catalogue=cat, fold=f, seconds=sec, lo=band[0], hi=band[1],
                             max_stop=result.value, argmax=result.where, knots=result.cuts,
                             spline_check=result.endpoint_error, contraction=s,
                             constrained_stop=after.value,
                             constrained_mean=np.average(rule.costs(revised)[0], weights=w)))
        print(cat, "fold", f, factors[f], flush=True)
    pd.DataFrame(rows).to_csv(dest/f"stop_panels_{cat}.csv", index=False, float_format="%.12g")
    with np.load(folder/"actions2.npz") as data:
        ref, a = data["mix"], data["P2"]
    out = dict(mix=ref, P2=a, stop_constrained=ref+factors[fold]*(a-ref))
    scored = table_for(cat, out, y, ev, group)
    scored.to_csv(dest/f"stop_check_{cat}.csv", index=False, float_format="%.12g")
    print(scored[["method","seconds","d_MAE","d_tail","CVaR95","CVaR99"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues", choices=THRESHOLDS, nargs="+")
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--dest", type=Path, default=Path("results"))
    args = ap.parse_args()
    for cat in args.catalogues:
        audit(args.root/cat, cat, args.dest)
