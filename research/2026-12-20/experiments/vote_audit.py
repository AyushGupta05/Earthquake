"""P49. Retrospective comparison of a high-label forecast-pair vote."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.head_panel import read_heads
from experiments.ledger import context,record
from experiments.projection import UniformBins
from experiments.replay import DURATIONS,median
from experiments.screen import HEADS
from experiments.stops_audit import pool_estimate
from experiments.useful_vote import NAMES,learn,decide


def calibrate(tag,folder,ctx,dest):
    reports,weights = [],[]
    for k in range(5):
        heads,ix,w = read_heads(folder,k,tag.endswith("_local"))
        if np.intersect1d(ctx["seq"][ix],ctx["seq"][ctx["fold"]==k]).size:
            raise ValueError("Evaluation sequences in vote fitting")
        pool = np.empty((len(ix),len(DURATIONS)))
        for j,d in enumerate(DURATIONS):
            p = np.mean([heads[key][:,j] for key in HEADS],axis=0,dtype=float)
            pool[:,j] = UniformBins(p).quantile(.5)
        eq = median(heads["eqdgr"])
        vote = learn(ctx["y"][ix],w,ctx["n"][ix],pool,eq,CUTOFF[tag])
        weights.append(vote)
        for j,d in enumerate(DURATIONS):
            reports.append(dict(catalogue=tag,fold=k,seconds=d,**column(vote,j)))
    pd.DataFrame(reports).to_csv(dest/f"vote_{tag}_fits.csv",index=False,float_format="%.17g")
    return weights


def column(vote,j):
    return {key:float(x[j]) if key=="separate" else float(x) for key,x in vote.items()}


def run(tag,root,dest,stages):
    folder = root/tag
    ctx = context(tag,root)
    weights = calibrate(tag,folder,ctx,dest)
    for stage in stages:
        suffix = "" if stage=="archive" else "_"+stage
        table = {}
        def load(stem,names):
            with np.load(folder/(stem+".npz")) as z:
                if "mix" in table:
                    np.testing.assert_array_equal(z["mix"],table["mix"])
                else:
                    table["mix"] = z["mix"]
                table.update({name:z[name] for name in names})
        if stage=="archive":
            key = "actions_m"+str(CUTOFF[tag]) if tag.endswith("_local") else "actions"
        else:
            key = f"check_{stage}_extended"
        load(key,["eqdgr"])
        load("steps"+suffix,["P45_peer","P45_site","P45"])
        load("uncross"+suffix,["P36_binary_mean","P36","P36_raw"])
        load("localdir"+suffix,["P37_sensor"])
        ref = table["mix"]
        pool = pool_estimate(tag,folder,stage,CUTOFF[tag])
        arguments = [pool]+[table[k] for k in ("eqdgr","P45_peer","P36_binary_mean","P45_site",
                    "P45","P37_sensor","P36","P36_raw")]
        if any(z.shape!=ref.shape for z in arguments):
            raise ValueError("Inconsistent test arrays")
        rows = []
        points = {name:np.full(ref.shape,np.nan) for name in NAMES}
        for j,d in enumerate(DURATIONS[:ref.shape[1]]):
            for k in range(5):
                ix = ctx["fold"]==k
                vals = decide(column(weights[k],j),*(z[ix,j] for z in arguments))
                for key,z in vals.items():
                    points[key][ix,j] = z
            for key,values in points.items():
                a = values[:,j]
                if not np.isfinite(a).all():
                    raise ArithmeticError("Incomplete prediction")
                row = record(tag,key,d,a,ref[:,j],ctx)
                gained = row["point_pass"]
                for desc,baseline in (("pool",pool),("eqdgr",table["eqdgr"])):
                    change = abs(a-ctx["y"])-abs(baseline[:,j]-ctx["y"])
                    dm,dh = change.mean(),change[ctx["high"]].mean()
                    row[f"d_{desc}_MAE"],row[f"d_{desc}_tail"] = dm,dh
                    gained = gained and dm<=0. and dh<0.
                rows.append(dict(**row,all_three=gained))
        save(folder,"vote"+suffix,mix=ref,**points)
        df = pd.DataFrame(rows)
        df.to_csv(dest/f"ledger_{tag}_vote{suffix}.csv",index=False,float_format="%.16g")
        print(tag,stage,df.groupby("method").agg(point=("point_pass","sum"),all3=("all_three","sum"),
            mean=("pct_all","mean"),high=("pct_high","mean"),max_pool=("d_pool_MAE","max"),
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
            run(tag,a.root,a.dest,a.stages)
