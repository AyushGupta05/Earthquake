"""Pool fold-specific local fits without using verification labels in pricing."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.confirm import variants, RHO, SPEND
from experiments.dominance import Dominance
from experiments.evaluate import compare
from experiments.local_fit import PRIMARY, EXTRA, HEADS
from experiments.metrics import metadata, summarize
from experiments.pricing import fit, price, choose
from experiments.projection import UniformBins, prior_from_train
from experiments.replay import DURATIONS, median
from experiments.screen import read
from experiments.stress import both_preserved
from experiments.training_panel import stratify


def average(folder, h, f, seeds, rows, n_train, audit):
    v = np.zeros((len(rows), 3, 101), dtype=np.float32)
    for s in seeds:
        path = folder/h/f"f{f}_s{s}.npz"
        with np.load(path) as obj:
            if not np.array_equal(obj["idx"], rows) or int(obj["n_train"]) != n_train:
                raise ValueError("Row alignment or training size error")
            prob = obj["pmf"]
            if prob.shape != v.shape or not np.isfinite(prob).all() or (prob < 0).any():
                raise ValueError("Invalid seed output")
            audit[f, h, s] = dict(fold=f, head=h, seed=s, n_params=int(obj["n_params"]),
                                  n_train=n_train, nll_first=obj["losses"][0], nll_last=obj["losses"][-1])
        v += prob
    return (v/len(seeds)).astype("f2")


def assemble(folder, y, fold, threshold, extra):
    """Save the model pool and reference on both training panels and held-out rows."""
    audit = {}
    path = folder/"pricing"
    path.mkdir(exist_ok=True)
    heads = HEADS + (("free15",) if extra else ())
    maps = {h: np.lib.format.open_memmap(folder/(h+"_local.part.npy"), "w+", "f2",
                                        (len(y), 3, 101)) for h in heads}
    for f in range(5):
        tr = np.flatnonzero(fold != f)
        te = np.flatnonzero(fold == f)
        ix, w = stratify(tr, y[tr], threshold, 24000, 88243+f)
        rows = np.r_[te, ix]
        panel = {}
        for h in heads:
            base, seeds = ("mix", PRIMARY+EXTRA) if h == "free15" else (h, PRIMARY)
            q = average(folder, base, f, seeds, rows, len(tr), audit)
            maps[h][te] = q[:len(te)]
            panel[h] = q[len(te):].copy()
        p = np.mean([panel[h] for h in HEADS], axis=0, dtype=float).astype("f4")
        tmp = path/f"panel{f}.tmp.npz"
        np.savez(tmp, p=p, ix=ix, weight=w, r=median(panel["mix"]), **panel)
        tmp.replace(path/f"panel{f}.npz")
    for h, v in maps.items():
        v.flush()
        (folder/(h+"_local.part.npy")).replace(folder/(h+"_identity.npy"))
    return pd.DataFrame(audit.values())


def free_prices(folder, threshold, fold):
    pars = np.zeros((2, 5, 3))
    info = []
    for f in range(5):
        with np.load(folder/"pricing"/f"panel{f}.npz") as m:
            w, r, p, free, ix = [m[key] for key in ["weight", "r", "p", "free15", "ix"]]
        if (fold[ix] == f).any():
            raise ValueError("Outer fold present in price panel")
        for i, (pred, ref) in enumerate(((free, r), (p, median(free)))):
            for j, sec in enumerate(DURATIONS):
                model = Dominance(UniformBins(pred[:, j]), ref[:, j], threshold, RHO)
                k, m0, c = price(model, w, SPEND)
                pars[i, f, j] = k
                info.append(dict(model=["free15_center", "free15_ref"][i], fold=f, seconds=sec,
                                 price=k, training_min_cost=m0, training_cost=c))
    return pars, pd.DataFrame(info)


def score(cat, folder, results, data, threshold, extra):
    y, f, ev, group = data
    tag = f"{cat}_local_m{threshold}"
    base_p = read(folder)
    free = read(folder, ["free15"])["free15"] if extra else None
    ks, details = fit(folder, threshold, f, RHO, [SPEND])
    details.to_csv(results/f"prices_{tag}.csv", index=False)
    if extra:
        kf, freport = free_prices(folder, threshold, f)
        freport.to_csv(results/f"free_prices_{tag}.csv", index=False)
    prior = prior_from_train(y, f, threshold)
    out = {}
    for j in range(0, len(y), 4096):
        s = slice(j, j+4096)
        p = {h: v[s] for h, v in base_p.items()}
        original, _ = compare(p, threshold, prior[s])
        updates, _ = variants(p, threshold, ks[0, f[s]])
        pts = {**original, **updates}
        ref, a = pts["mix"], pts["P2"]
        pts["P2_margin_both"] = both_preserved(ref, a, threshold)
        if extra:
            pts["free15"] = median(free[s]).astype(float)
            m1 = Dominance(UniformBins(free[s].reshape(-1, 101)), ref.ravel(), threshold, RHO)
            m2 = Dominance(UniformBins(np.mean([v.reshape(-1, 101) for v in p.values()],
                                               axis=0, dtype=float)),
                           pts["free15"].ravel(), threshold, RHO)
            for i, (name, rule) in enumerate((("P2_free15_center", m1), ("P2_free15_ref", m2))):
                pts[name] = choose(rule, kf[i, f[s]].ravel()).reshape(-1, 3)
        for name, v in pts.items():
            if name not in out:
                out[name] = np.empty((len(y), 3))
            out[name][s] = v
    rows = []
    for name, val in out.items():
        for refname in (["mix", "free15"] if extra else ["mix"]):
            base = out[refname]
            for j, sec in enumerate(DURATIONS):
                report = summarize(y, ev, group, threshold, val[:, j], base[:, j])
                crosses = (val[:, j] >= threshold) & (base[:, j] < threshold)
                if (name in ["P2", "P1", "P2_free15_center", "P2_margin_both"] and refname=="mix"
                    or name=="P2_free15_ref" and refname=="free15"):
                    if report["tail_harmed"] or report["alert_flips"]:
                        raise ValueError("Protection failure")
                rows.append(dict(catalogue=cat, method=name, threshold=threshold, seconds=sec,
                                 reference=refname, new_false_crossings=(crosses & (y<threshold)).sum(),
                                 new_true_crossings=(crosses & (y>=threshold)).sum(), **report))
    frame = pd.DataFrame(rows)
    frame.to_csv(results/f"confirm_{tag}.csv", index=False, float_format="%.12g")
    np.savez(folder/f"actions_m{threshold}.npz", **out)
    print(frame[(frame.method=="P2")][["seconds","reference","d_MAE","d_tail","tail_harmed",
                                       "high_groups","alert_flips"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogue", choices=("geofon", "ceed"))
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--dest", type=Path, default=Path("results"))
    ap.add_argument("--primary-only", action="store_true")
    args = ap.parse_args()
    cat = args.catalogue
    data = metadata(args.root/cat, cat, full=(cat!="ceed"))
    thresholds = [7] if cat=="geofon" else [5, 4]
    extra = not args.primary_only
    audit = assemble(args.folder, data[0], data[1], thresholds[0], extra)
    audit.to_csv(args.dest/f"local_runs_{cat}.csv", index=False)
    for t in thresholds:
        score(cat, args.folder, args.dest, data, t, extra)


if __name__ == "__main__":
    main()
