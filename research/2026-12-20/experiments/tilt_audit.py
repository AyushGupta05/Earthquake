"""P19. Test the common exposure tilt separately from the uncertainty and probe controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.coverage_audit import load,study_sample,summarize
from experiments.coverage_tilt import learn,issue,sharp_gap,difference_bound
from experiments.decision import CUTOFF
from experiments.ledger import context
from experiments.probe import design,fit
from experiments.projection import UniformBins
from experiments.replay import DURATIONS


def drift(cover,y,n):
    """A descriptive change in size composition conditional on label. No test refit."""
    count = cover.count
    cols = np.union1d(count,n)
    p = np.zeros((101,len(cols)))
    p[:,np.searchsorted(cols,count)] = cover.kernel
    assigned = np.floor((y+.5)*10.+.5).astype(int).clip(0,100)
    key = len(cols)*assigned+np.searchsorted(cols,n)
    a = np.bincount(key,minlength=101*len(cols)).reshape(101,len(cols))
    total = a.sum(axis=1,keepdims=True)
    return dict(unseen_count=float(np.mean(~np.isin(n,count))),
        conditional_tv=float(np.abs(a-p*total).sum()/(2.*len(y))),
        empirical_bins=int(np.count_nonzero(total)),
        log_range=cover.universal[0],event_range=np.ptp(cover.event),
        event_shortfall=difference_bound(cover.ratio,cover.event),
        endpoints_shortfall=difference_bound(cover.ratio,cover.endpoints),
        common_excess=sharp_gap(cover.ratio,cover.universal),
        relaxed_range=cover.relaxed[0],relaxed_gap=difference_bound(cover.ratio,cover.relaxed))


def run(tag, root, dest, stages):
    ctx = context(tag,root)
    folder = root/tag
    t = CUTOFF[tag]
    y,fold,n = ctx["y"],ctx["fold"],ctx["n"]
    original,static = study_sample(tag,root,ctx)
    data = {k:load(tag,root,k,static,len(y),original) for k in stages}
    pts = {k:dict(mix=v[1]) for k,v in data.items()}
    fits, reports, tables = [], [], []
    for k in range(5):
        train = fold!=k
        test = np.flatnonzero(~train)
        with np.load(folder/"pricing"/f"panel{k}.npz") as z:
            tr,w,p,r = (z[key] for key in ("ix","weight","p","r"))
        if (fold[tr]==k).any():
            raise ValueError("Overlapping training and evaluation")
        cover = learn(y[train], n[train])
        fits.append(dict(catalogue=tag,fold=k,**drift(cover,y[test],n[test])))
        tables.append(dict(fold=k,**{key:getattr(cover,key).tolist()
                        for key in ("universal","endpoints","event","relaxed")}))
        for j,sec in enumerate(DURATIONS):
            if all(v[1].shape[1]<=j for v in data.values()):
                continue
            f = UniformBins(p[:,j])
            design_train = design(f,r[:,j],t,original[tr,j],static[tr])
            model = fit(f,r[:,j],t,design_train,y[tr],w,"P15")
            for label,(pool,base,spec) in data.items():
                if j>=base.shape[1]:
                    continue
                for start in range(0,len(test),8192):
                    ix = test[start:start+8192]
                    batch = UniformBins(pool(ix,j))
                    ref = base[ix,j]
                    x = design(batch,ref,t,spec[ix,j],static[ix])
                    h,_ = model.predict(batch,x)
                    actions,bound = issue(batch,h,ref,t,cover)
                    for method,a in actions.items():
                        if method not in pts[label]:
                            pts[label][method] = np.full_like(base,np.nan)
                        pts[label][method][ix,j] = a
                    delta = np.abs(actions["P19"]-y[ix])-np.abs(ref-y[ix])
                    for mode,wt in (("row",np.ones(len(ix))),("event",1./n[ix])):
                        reports.append(dict(catalogue=tag,fold=k,stage=label,seconds=sec,
                            weights=mode,den=wt.sum(),bound=(wt*bound).sum(),actual=(wt*delta).sum()))
        print(tag,"tilt",k,flush=True)
    for label,table in pts.items():
        suffix = "" if label=="archive" else "_"+label
        summarize(tag,ctx,folder,dest,table,suffix,stem="tilt")
    suffix = "" if "archive" in stages else "_"+("_".join(stages))
    stem = f"{tag}{suffix}"
    (dest/f"tilts_{stem}.json").write_text(json.dumps(tables,allow_nan=False)+"\n")
    pd.DataFrame(fits).to_csv(dest/f"tilt_shift_{stem}.csv",index=False)
    frame = pd.DataFrame(reports).groupby(["catalogue","fold","stage","seconds","weights"],
                                         as_index=False)[["den","bound","actual"]].sum()
    for key in ("bound","actual"):
        frame[key] /= frame.den
    frame.to_csv(dest/f"tilt_cost_{stem}.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+", choices=tuple(CUTOFF))
    p.add_argument("--stages", nargs="+", choices=("archive","prefix","trigger"), default=["archive"])
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
