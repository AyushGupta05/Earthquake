"""Single-record reproduction and warm CPU timings for newer field rules."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from experiments.decision import CUTOFF
from experiments.replay import DURATIONS
from experiments.station import Rules,Station
from experiments.station_example import examples
from experiments.station_pack import TESTS
from experiments.station_policy import FieldRules,filename


def run(args):
    tag,root,dest=args.catalogue,args.root,args.dest
    src=tag.split("_")[0]
    folder=root/tag
    fold,one=examples(src,args.study,root)
    with np.load(root/src/"meta.npz") as data:
        sta,fam=data["station"],data["family"]
    with np.load(root/src/"motion.npz") as info:
        accelerometer=info["acc"]
    if args.row is not None and (not 0<=args.row<len(fold) or args.seconds not in DURATIONS):
        raise ValueError("Select a row and one deadline")
    weights=root if tag.endswith("_local") else args.weights
    def load(k):
        policy=FieldRules(filename(dest,tag,k),tag,k)
        base=Station(Rules(dest/f"station_{tag}.json",tag,k),args.study,weights)
        return policy,base
    def example(i,d):
        return (*one(i,d),accelerometer[i],(sta[i],fam[i]))
    if args.row is not None:
        rule,model=load(int(fold[args.row]))
        output=rule.forecast(model,*example(args.row,args.seconds),only_free=args.only_free)
        print(json.dumps(output,indent=2,allow_nan=False))
        return
    rng=np.random.default_rng(5723)
    if args.samples<1:
        raise ValueError("Use a positive sample count")
    trials=[rng.choice(np.flatnonzero(fold==k),args.samples,replace=False) for k in range(5)]
    selected=np.concatenate(trials)
    suffix="" if tag.endswith("_local") else "_prefix"
    ref={}
    for source,names in TESTS.items():
        file="strict_prefix_probe" if source=="probe" and suffix else source+suffix
        with np.load(folder/(file+".npz")) as z:
            for key in names:
                ref[key]=z[key][selected]
            if "mix" in z:
                ref["mix"]=z["mix"][selected]
    logs=[]
    for k,rows in enumerate(trials):
        start=perf_counter_ns()
        rule,model=load(k)
        load_ms=(perf_counter_ns()-start)*1.e-6
        for j,d in enumerate(DURATIONS):
            for limited in ([True] if args.only_free else [True,False]):
                rule.forecast(model,*example(rows[0],d),only_free=limited)
                for pos,i in enumerate(rows):
                    item=example(i,d)
                    start=perf_counter_ns()
                    value=rule.forecast(model,*item,only_free=limited)
                    elapsed=(perf_counter_ns()-start)*1.e-6
                    if not np.isfinite(list(value.values())).all():
                        raise ArithmeticError("Nonfinite station predictions")
                    diff={"abs_"+key:abs(value[key]-v[k*args.samples+pos,j])
                          for key,v in ref.items() if key in value}
                    if not limited and len(diff)!=len(ref):
                        raise ArithmeticError("Incomplete rule evaluation")
                    logs.append(dict(catalogue=tag,fold=k,seconds=d,row=i,models=3 if limited else 15,
                        load_ms=load_ms,elapsed_ms=elapsed,**diff))
        print(tag,"single-station",k,flush=True)
    df=pd.DataFrame(logs)
    path=f"decisions_{tag}_timing"+("_free" if args.only_free else "")+".csv"
    df.to_csv(dest/path,index=False)
    print(df.groupby(["models","seconds"]).elapsed_ms.agg(["count","median","max"]).round(3))
    print(df[[k for k in df if k.startswith("abs_")]].max().round(6).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("catalogue",choices=CUTOFF)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--samples",type=int,default=12)
    p.add_argument("--row",type=int)
    p.add_argument("--seconds",type=int,choices=DURATIONS)
    p.add_argument("--only-free",action="store_true")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(p.parse_args())
