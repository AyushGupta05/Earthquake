"""P92. Oracle-only diagnosis of rescaling a proposed MAE correction."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.metrics import metadata
from experiments.replay import DURATIONS


def segment(a, b, y, ref, high):
    """Right derivatives and an all-record minimizer, computed with held-out y."""
    a, b, y, r = (np.asarray(v, dtype="f8") for v in (a, b, y, ref))
    high = np.asarray(high)
    if (a.ndim != 1 or not a.size or high.dtype != np.bool_
            or any(z.shape != a.shape for z in (b, y, r, high))
            or not all(np.isfinite(v).all() for v in (a, b, y, r))):
        raise ValueError("Need aligned finite vectors and a boolean high-label mask")
    shift = b - a
    res = a - y
    slope = np.where(res == 0., abs(shift), np.sign(res)*shift)
    move = shift != 0.
    step = 0.
    if move.any():
        # Only ratios strictly in (0,1) require division.
        d = shift[move]
        w = abs(d)
        t = np.where(d > 0., -res[move], res[move])
        t = np.clip(t, 0., w)/w
        order = np.argsort(t)
        c = np.cumsum(w[order])
        step = float(t[order[np.searchsorted(c, .5*c[-1])]])
    best = (a if step == 0. else b if step == 1. else a+step*shift)
    base, full, final = (abs(z-y) for z in (a, b, best))
    original = abs(r-y)

    def tail(v):
        return float(v[high].mean()) if high.any() else np.nan

    gain = float((final-base).mean())
    loss = float((full-base).mean())
    # Convexity of MAE gives independently checkable necessary bounds.
    if gain > min(0., loss)+1.e-11 or gain < step*slope.mean()-1.e-11:
        raise ArithmeticError("Inconsistent line minimizer")
    return dict(n=len(a), high=int(high.sum()), moved=int(move.sum()),
                ties=int(np.count_nonzero(move & (res == 0.))), step=step,
                distance=float(abs(shift).mean()), derivative=float(slope.mean()),
                high_derivative=tail(slope), d_base=float((base-original).mean()),
                d_base_high=tail(base-original), d_full=float((full-original).mean()),
                d_full_high=tail(full-original), d_opt=float((final-original).mean()),
                d_opt_high=tail(final-original), delta=loss, delta_high=tail(full-base),
                min_delta=gain, min_delta_high=tail(final-base))


def audit(source, dest, root, stage, tag):
    site = tag.split("_")[0]
    if (stage == "archive") != (tag == "ceed_local"):
        raise ValueError("Archive stage is reserved for corrected California")
    y, fold, _, _ = metadata(root/site, site, full=site != "ceed")
    path = source/stage
    ledger = pd.read_csv(path/f"{tag}_ledger.csv").query("method=='P90'")
    designs = pd.read_csv(path/f"{tag}_design.csv").query("method=='P90'")
    for data, fields, count in ((ledger, ["seconds"], 3), (designs, ["fold", "seconds"], 15)):
        if (len(data) != count or data.duplicated(fields).any()
                or not (data.catalogue == tag).all() or not (data.stage == stage).all()):
            raise ValueError("Design or ledger mismatch")
    out = []
    with np.load(root/tag/("mixgame_"+stage)/"predictions.npz") as f:
        r, a, b = (f[k] for k in ("mix", "base", "P90"))
    if any(v.shape != (len(y), 3) for v in (r, a, b)):
        raise ValueError("Incomplete set of forecasts")
    high = y >= CUTOFF[tag]
    for j, seconds in enumerate(DURATIONS):
        for k in (-1, *range(5)):
            mask = slice(None) if k < 0 else fold == k
            line = segment(a[mask, j], b[mask, j], y[mask], r[mask, j], high[mask])
            facts = dict(catalogue=tag, stage=stage, seconds=seconds, fold=k)
            if k < 0:
                row = ledger.set_index("seconds").loc[seconds]
                np.testing.assert_allclose([line["d_full"], line["d_full_high"]],
                                           [row.d_MAE, row.d_tail], rtol=0., atol=1.e-11)
            else:
                fit = designs.set_index(["fold", "seconds"]).loc[(k, seconds)]
                if fit.test != line["n"]:
                    raise ValueError("Test count mismatch")
                facts.update(fit_delta=fit.d_all, fit_delta_high=fit.d_high)
            out.append({**facts, **line})
    report = pd.DataFrame(out)
    (dest/stage).mkdir(parents=True, exist_ok=True)
    report.to_csv(dest/stage/f"{tag}_steps.csv", index=False, float_format="%.16g")
    print(report[report.fold == -1][["catalogue", "stage", "seconds", "step", "derivative",
                                      "d_base", "d_full", "d_opt"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+", choices=[v for v in CUTOFF if v != "geofon_local"])
    p.add_argument("--stage", required=True,
                   choices=("prefix", "three-prefix", "pilot", "three-pilot", "full",
                            "three-full", "archive"))
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--source", type=Path, default=Path("results/mixgame"))
    p.add_argument("--dest", type=Path, default=Path("results/steps"))
    args = p.parse_args()
    for name in args.tags:
        audit(args.source, args.dest, args.root, args.stage, name)
