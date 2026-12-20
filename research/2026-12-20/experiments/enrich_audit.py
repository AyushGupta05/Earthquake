"""P47. Compare an enrichment selector with three historical references."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.enrichment import decisions,probability,rate,fractions
from experiments.ledger import context,record
from experiments.projection import UniformBins
from experiments.replay import DURATIONS
from experiments.screen import read


def primary(tag,folder,t,stage):
    if stage=="archive":
        heads = read(folder)
        def get(ix,j):
            return np.mean([a[ix,j] for a in heads.values()],axis=0,dtype=float)
        key = "actions_m"+str(int(t)) if tag.endswith("_local") else "actions"
    else:
        mass = np.load(folder/f"check_pool_{stage}.npy",mmap_mode="r")
        def get(ix,j):
            return mass[ix,j]
        key = "check_"+stage+"_extended"
    with np.load(folder/(key+".npz")) as z:
        r,a = z["mix"],z["eqdgr"]
    q,pool = np.empty_like(r,dtype=float),np.empty_like(r,dtype=float)
    for start in range(0,len(r),16384):
        ix = slice(start,start+16384)
        for j in range(r.shape[1]):
            f = get(ix,j)
            q[ix,j] = probability(f,t)
            pool[ix,j] = UniformBins(f).quantile(.5)
    return r,a,pool,q


def run(tag,stage,root,dest):
    folder = root/tag
    ctx = context(tag,root)
    suffix = "" if stage=="archive" else "_"+stage
    t = CUTOFF[tag]
    y,high = ctx["y"],ctx["high"]
    r,eq,pool,q = primary(tag,folder,t,stage)
    with np.load(folder/f"steps{suffix}.npz") as z:
        np.testing.assert_array_equal(r,z["mix"])
        u,a = z["P45_peer"],z["P45"]
    with np.load(folder/f"uncross{suffix}.npz") as z:
        np.testing.assert_array_equal(r,z["mix"])
        v,strong,raw = z["P36_binary_mean"],z["P36"],z["P36_raw"]
    p = np.broadcast_to(rate(ctx["fold"],high)[:,None],q.shape)
    moves = fractions(q,p)["P47"]
    output = decisions(p,q,u,v,a,pool,strong,raw)
    logs = []
    for name,z in output.items():
        for j,d in enumerate(DURATIONS[:z.shape[1]]):
            row = record(tag,name,d,z[:,j],r[:,j],ctx)
            gained = row["point_pass"]
            for desc,baseline in (("pool",pool),("eqdgr",eq)):
                change = abs(z[:,j]-y)-abs(baseline[:,j]-y)
                dm,dh = change.mean(),change[high].mean()
                row[f"d_{desc}_MAE"],row[f"d_{desc}_tail"] = dm,dh
                gained = gained and dm<=0. and dh<0.
            logs.append(dict(**row,all_three=gained,main_weight=moves[:,j].mean(),
                             main_high=moves[high,j].mean()))
    df = pd.DataFrame(logs)
    save(folder,"enrich"+suffix,mix=r,**output)
    df.to_csv(dest/f"ledger_{tag}_enrich{suffix}.csv",index=False,float_format="%.16g")
    print(tag,stage,df.groupby("method").agg(point=("point_pass","sum"),all3=("all_three","sum"),
        mean=("pct_all","mean"),tail=("pct_high","mean"),max_pool=("d_pool_MAE","max"),
        max_eq=("d_eqdgr_tail","max")).round(6).to_string(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--stages",nargs="+",choices=("archive","prefix","trigger"),default=["archive"])
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            for stage in a.stages:
                run(tag,stage,a.root,a.dest)
