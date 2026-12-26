"""P17. Evaluate a multiplicity-robust forest plus controls, one sequence fold at a time."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.coverage_forest import fit
from experiments.decision import CUTOFF
from experiments.ledger import context, record
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.replay import median, DURATIONS
from experiments.screen import read
from experiments.strict_probe import aligned


def load(tag, root, stage, static, n, original):
    folder = root/tag
    if stage=="archive":
        heads = read(folder)
        def pool(ix, j):
            return np.mean([v[ix,j] for v in heads.values()], axis=0, dtype=float)
        return pool, median(heads["mix"]).astype(float), original
    if tag.endswith("_local") or (stage=="trigger" and tag!="chile"):
        raise ValueError("Incompatible test inputs")
    with np.load(folder/f"check_{stage}_extended.npz") as z:
        ref = z["mix"].astype(float)
    pmf = np.load(folder/f"check_pool_{stage}.npy", mmap_mode="r")
    if pmf.shape!=(*ref.shape,101):
        raise ValueError("Incomplete strict predictions")
    spec = aligned(folder, True, stage, tag, static, n) if stage=="trigger" else original
    return lambda i,j:pmf[i,j], ref, spec


def study_sample(tag, root, ctx):
    src = tag.split("_")[0]
    with np.load(root/src/"meta.npz") as z:
        static = z["static"]
        if "sta_lat" in z:
            static = np.column_stack((static, z["sta_lat"], z["sta_lon"]))
    original = aligned(root/src, False, "prefix", src, static, len(ctx["y"]))
    return original, static


def summarize(tag, ctx, folder, dest, table, suffix, stem="coverage"):
    t = CUTOFF[tag]
    ref = table["mix"]
    rows = []
    for key, a in table.items():
        if key=="mix":
            continue
        if (a.shape!=ref.shape or not np.isfinite(a).all() or (a<ref-1.e-10).any()
                or (a>ceiling(ref,t)+1.e-10).any()
                or any(((a>=v)!=(ref>=v)).any() for v in (3.95,t-.05,t))):
            raise ArithmeticError("Protection failed for "+key)
        for j,d in enumerate(DURATIONS[:a.shape[1]]):
            rows.append(record(tag, key, d, a[:,j], ref[:,j], ctx))
    scores = pd.DataFrame(rows)
    np.savez(folder/(stem+suffix+".npz"), **table)
    scores.to_csv(dest/f"ledger_{tag}_{stem}{suffix}.csv", index=False, float_format="%.16g")
    print(tag,suffix,scores.groupby("method").agg(passed=("point_pass","sum"),
        robust=("profile_pass","sum"), worst=("d_MAE","max"), upper=("worst_all","max"),
        tail=("d_tail","mean"), band=("band_pass","sum")).round(6).to_string())


def run(tag, root, dest, stages):
    if len(set(stages))!=len(stages):
        raise ValueError("Duplicate stage")
    ctx = context(tag,root)
    folder = root/tag
    t = CUTOFF[tag]
    y, fold, seq, n = (ctx[k] for k in ("y","fold","seq","n"))
    original, static = study_sample(tag, root, ctx)
    data = {key:load(tag, root, key, static, len(y), original) for key in stages}
    pts = {k:dict(mix=d[1]) for k,d in data.items()}
    for k in range(5):
        with np.load(folder/"pricing"/f"panel{k}.npz") as z:
            tr,w,p,r = (z[key] for key in ("ix","weight","p","r"))
        test = np.flatnonzero(fold==k)
        if (fold[tr]==k).any() or np.intersect1d(seq[test],seq[tr]).size:
            raise ValueError("Training and held-out sequences overlap")
        for j in range(max(ref.shape[1] for _,ref,_ in data.values())):
            model = fit(UniformBins(p[:,j]), r[:,j], t, original[tr,j],
                        static[tr], y[tr], w, n[tr], seq[tr])
            for label,(pool,base,spec) in data.items():
                if j>=base.shape[1]:
                    continue
                for b in range(0,len(test),8192):
                    ix = test[b:b+8192]
                    predictions = model.issue(UniformBins(pool(ix,j)), base[ix,j],
                                              spec[ix,j], static[ix])
                    for key,v in predictions.items():
                        if key not in pts[label]:
                            pts[label][key] = np.full_like(base,np.nan)
                        pts[label][key][ix,j] = v
        print(tag,"coverage",k,flush=True)
    for label,table in pts.items():
        suffix = "" if label=="archive" else "_"+label
        summarize(tag, ctx, folder, dest, table, suffix)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+", choices=tuple(CUTOFF))
    p.add_argument("--stages", nargs="+", choices=("archive","prefix","trigger"), default=["archive"])
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag, a.root, a.dest, a.stages)
