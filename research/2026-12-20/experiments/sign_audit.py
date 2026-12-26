"""Learning paired error signs on dedicated calibration splits. Compare in-sample fits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.metrics import metadata, summarize
from experiments.pricing import guarded_cap
from experiments.projection import UniformBins
from experiments.replay import THRESHOLDS, DURATIONS, median
from experiments.screen import read
from experiments.signs import calibrated, features, fit_sign, group_partition


def input_table(p, ref, j, threshold):
    n = len(ref)
    x, q = [], []
    for start in range(0,n,12288):
        ids = slice(start,start+12288)
        f = UniformBins(np.mean([v[ids,j] for v in p.values()],axis=0,dtype=float))
        z, u = features(f,ref[ids],threshold)
        x.append(z)
        q.append(u)
    return np.concatenate(x),np.concatenate(q)


def fit_prob(x, q, y, ref, fold, blocks, group, t, j, panels):
    train_prob = np.empty_like(q)
    valid_prob = np.empty_like(q) if blocks is not None else None
    stats = []
    for f in range(5):
        test = np.flatnonzero(fold==f)
        panel = panels/f"panel{f}.npz"
        with np.load(panel) as v:
            ix, r, w, prob = v["ix"],v["r"][:,j],v["weight"],v["p"][:,j]
        if (fold[ix]==f).any():
            raise ValueError("Training panel contains outer test sequences")
        tx, tq = features(UniformBins(prob),r,t)
        training = fit_sign(tx,tq,y[ix]<=r,w)
        train_prob[test] = training.prob(x[test],q[test])
        if blocks is None:
            stats.append(dict(fold=f, seconds=DURATIONS[j],block=-1,n_training_panel=len(ix),
                              n_calibration=0,calibration_groups=0,n_target=len(test),
                              target_groups=np.unique(group[test]).size))
            continue
        for block in range(3):
            fit = test[blocks[test]!=block]
            target = test[blocks[test]==block]
            units, inv, n = np.unique(group[fit],return_inverse=True,return_counts=True)
            if not len(target) or np.intersect1d(units,group[target]).size:
                raise ValueError("Calibration group leakage")
            model = fit_sign(x[fit],q[fit],y[fit]<=ref[fit],np.minimum(1.,256./n[inv]))
            valid_prob[target] = model.prob(x[target],q[target])
            stats.append(dict(fold=f, seconds=DURATIONS[j],block=block, n_training_panel=len(ix),
                              n_calibration=len(fit), calibration_groups=len(units),
                              n_target=len(target), target_groups=np.unique(group[target]).size))
    return train_prob,valid_prob,stats


def optional_partition(fold,group):
    # A single large sequence can occupy an entire original fold.
    # Never split such a sequence or report partially covered cross-calibration.
    if any(len(np.unique(group[fold==f]))<3 for f in range(5)):
        print("Cross-calibration omitted. At least one fold has fewer than three sequences.")
        return None
    return group_partition(fold,group)


def run(cat, root, dest):
    local = cat.endswith("_local")
    src = cat.split("_")[0]
    y,fold,ev,group = metadata(root/src, src, full=src!="ceed")
    t = 5 if src=="ceed" else THRESHOLDS[src]
    suffix = f"{cat}_m{t}" if local else cat
    folder = root/cat
    blocks = optional_partition(fold,group)
    p = read(folder)
    ref = median(p["mix"]).astype(float)
    price = pd.read_csv(dest/f"prices_{suffix}.csv").pivot(index="fold",columns="seconds",values="price").to_numpy()
    with np.load(folder/(f"actions_m{t}.npz" if local else "actions2.npz")) as old:
        if not np.array_equal(ref,old["mix"]):
            raise ValueError("Baseline changed")
        base = old["P2"]
    rows, scores, groups = [], [], []
    outputs = dict(mix=ref,P2=base)
    for j,sec in enumerate(DURATIONS):
        r = ref[:,j]
        x, raw = input_table(p,r,j,t)
        train, split, stats = fit_prob(x,raw,y,r,fold,blocks,group,t,j,folder/"pricing")
        groups.extend(stats)
        for key, q in (("pool",raw),("in_sample",train),("cross",split)):
            if q is None:
                continue
            sign = y<=r
            u = np.clip(q,.00001,.99999)
            scores.append(dict(model=key,seconds=sec, brier=np.square(q-sign).mean(),
                               sign_logloss=np.where(sign,-np.log(u),-np.log1p(-u)).mean(),
                               observed=sign.mean(), estimate=q.mean()))
        for start in range(0,len(y),8192):
            sl = slice(start,start+8192)
            f = UniformBins(np.mean([v[sl,j] for v in p.values()],axis=0,dtype=float))
            rr = r[sl]
            price_i = price[fold[sl],j]
            pool = f.quantile(.5)
            cap = np.minimum(np.maximum(rr,2*t-rr),guarded_cap(rr))
            local_pts = dict(pool=pool, pool_protected=pool.clip(rr,cap))
            signals = [("train_sign",train[sl])]
            if split is not None:
                signals.append(("split_sign",split[sl]))
            for key,u in signals:
                local_pts[key] = calibrated(f,rr,t,u,price_i)
                local_pts[key+"_zero_price"] = calibrated(f,rr,t,u,0.)
                local_pts[key+"_ordinary"] = calibrated(f,rr,t,u,0.,1.,False)
                local_pts[key+"_ordinary_protected"] = calibrated(f,rr,t,u,0.,1.)
                local_pts[key+"_weighted"] = calibrated(f,rr,t,u,price_i,1.,False)
            # Low-cost positive movement with the three unconstrained heads.
            free = UniformBins(np.mean([p[h][sl,j] for h in ["mix","mixgr","mixdgr"]],axis=0,dtype=float))
            local_pts["free_no_price"] = free.quantile(.47).clip(rr,cap)
            for k,a in local_pts.items():
                if k not in outputs:
                    outputs[k] = np.empty_like(ref)
                outputs[k][sl,j] = a
    for key,v in outputs.items():
        for j,sec in enumerate(DURATIONS):
            metrics = summarize(y,ev,group,t,v[:,j],ref[:,j])
            if key in ["split_sign","train_sign","free_no_price"] and (metrics["tail_harmed"] or metrics["alert_flips"]):
                raise ValueError("Protection failure")
            new = (v[:,j]>=t)&(ref[:,j]<t)
            rows.append(dict(catalogue=cat,method=key,seconds=sec,**metrics,
                             new_false_crossings=(new&(y<t)).sum(),new_true_crossings=(new&(y>=t)).sum()))
    frame = pd.DataFrame(rows)
    frame.to_csv(dest/f"sign_{cat}.csv",index=False,float_format="%.12g")
    pd.DataFrame(groups).to_csv(dest/f"sign_groups_{cat}.csv",index=False)
    pd.DataFrame(scores).to_csv(dest/f"sign_calibration_{cat}.csv",index=False)
    np.savez(folder/"sign_actions.npz",**{k:outputs[k] for k in
                                         ("train_sign","split_sign","free_no_price") if k in outputs})
    print(cat,frame[frame.method.isin(["P2","free_no_price","split_sign","train_sign"])][
        ["method","seconds","d_MAE","d_tail","d_event_tail"]].round(6).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=list(THRESHOLDS)+["geofon_local","ceed_local"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args=p.parse_args()
    for cat in args.catalogues:
        run(cat,args.root,args.dest)
