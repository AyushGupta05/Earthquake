"""P78 and paired outcomes for later scalar experiments on the same budgets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.fresh_split import clean
from experiments.ledger import record,context
from experiments.paired_profiles import comparisons
from experiments.progress_rule import controls
from experiments.replay import DURATIONS,THRESHOLDS
from experiments.stopping_users import inputs
from experiments.time_audit import STAGES
from experiments.triplet_score import load_results


def endpoints(root,tag,stage):
    t = CUTOFF[tag]
    three = stage.startswith("three-")
    mode = stage.removeprefix("three-")
    scale = "archive" if mode=="prefix" else mode
    if (tag=="ceed_local")!=(stage=="archive") or (tag=="ceed_local" and three):
        raise ValueError("Use archive for corrected California only")
    if three:
        ctx,z,_,_ = load_results(root,root/"three"/scale/tag,tag,scale)
        refs = {k:z[k] for k in ("mix","pool","eqdgr","free_corrected","P69")}
        ctrl = dict(anchor=z["P69_anchor"],full=z["P69"],tilt=z["P69_tilt"],
                    graph=z["P69_graph"],pool=z["pool"])
    else:
        ctx = context(tag,root)
        r,bank,_ = inputs(root,tag,t,stage)
        if scale=="archive":
            path = root/tag/("compact_prefix.npz" if mode=="prefix" else "compact.npz")
        else:
            ctx["keep"] = clean(root,tag,ctx["fold"])
            path = root/"fresh"/scale/tag/"forecasts_matched.npz"
        with np.load(path) as z:
            np.testing.assert_array_equal(z["mix"],r)
            np.testing.assert_array_equal(z["P58"],bank["P58"])
            ctrl = dict(anchor=z["P58_anchor"],full=bank["P58"],tilt=z["P58_tilt"],
                        graph=bank["P66"],pool=bank["pool"])
        refs = dict(mix=r,**{k:bank[k] for k in ("pool","eqdgr","P58","free15","ordinary")
                                 if k in bank})
    a = root/tag/("survival_"+stage)/"predictions.npz"
    if a.is_file():
        with np.load(a) as z:
            np.testing.assert_array_equal(z["mix"],refs["mix"])
            np.testing.assert_allclose(z["old"],ctrl["full"],atol=1.e-9,rtol=0.)
            ctrl.update({k:z[k] for k in ("direct","omit","resolved","P72")})
    expected = (len(ctx["y"]),len(DURATIONS))
    if any(v.shape!=expected or not np.isfinite(v).all() for v in (*refs.values(),*ctrl.values())):
        raise ValueError("Missing or invalid predictions")
    return ctx,refs,ctrl


def score(tag,stage,ctx,refs,out,dest,main):
    if (set(refs)&set(out) or not set(main)<=set(out) or not main or "mix" not in refs):
        raise ValueError("Specify distinct references and new forecasts")
    y,high = ctx["y"],ctx["high"]
    if (not high.any() or any(v.shape!=(len(y),3) or not np.isfinite(v).all()
                         for v in (*refs.values(),*out.values()))):
        raise ValueError("Missing observations or predictions")
    n = 3 if stage.startswith("three-") else 15
    rows,ledger = [],[]
    for j,d in enumerate(DURATIONS):
        errors = {key:abs(z[:,j]-y) for key,z in refs.items()}
        for name,z in out.items():
            x = z[:,j]
            if name in main:
                line = record(tag,name,d,x,refs["mix"][:,j],ctx)
                line.update(stage=stage,historical="prefix" in stage,models=n)
                ledger.append(line)
            loss = abs(x-y)
            for ref,base in errors.items():
                delta = loss-base
                a,b = float(delta.mean()),float(delta[high].mean())
                rows.append(dict(catalogue=tag,stage=stage,models=n,method=name,seconds=d,
                                 reference=ref,d_MAE=a,d_tail=b,point_pass=a<=0. and b<0.,
                                 harmed=int((delta[high]>0.).sum())))
    paired = pd.DataFrame(comparisons(tag,ctx,{**refs,**out},list(main),list(refs)))
    paired.insert(1,"stage",stage)
    small = pd.DataFrame(rows)
    dest.mkdir(parents=True,exist_ok=True)
    for name,df in (("paired",paired),("ledger",pd.DataFrame(ledger)),("controls",small)):
        df.to_csv(dest/f"{tag}_{name}.csv",index=False,float_format="%.16g")
    print(small[small.method.isin(main)].to_string(index=False),flush=True)


def run(root,dest,tag,stage):
    ctx,refs,ctrl = endpoints(root,tag,stage)
    values = [controls(CUTOFF[tag],d,**{k:z[:,j] for k,z in ctrl.items()})
              for j,d in enumerate(DURATIONS)]
    out = {k:np.column_stack([z[k] for z in values]) for k in values[0]}
    local = root/tag/("progress_"+stage)
    local.mkdir(parents=True,exist_ok=True)
    save(local,"predictions",mix=refs["mix"],**out)
    # An exact copy of the anchor also acts as a comparator for the primary row.
    refs["conservative"] = ctrl["anchor"]
    score(tag,stage,ctx,refs,out,dest/stage,("P78",))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results/progress"))
    p.add_argument("--stage",choices=STAGES,required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(a.root,a.dest,tag,a.stage)
