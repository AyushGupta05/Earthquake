"""Time P49 from one raw waveform and verify all cached endpoint combinations."""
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
from experiments.station import Station,Rules
from experiments.station_example import examples
from experiments.vote_station import VoteStation,combine


def verify(folder,stage,fold,g):
    suffix = "" if stage=="archive" else "_"+stage
    with np.load(folder/f"vote{suffix}.npz") as z:
        stored = z["P49"]
    with np.load(folder/f"steps{suffix}.npz") as z:
        left = z["P45_peer"]
    with np.load(folder/f"uncross{suffix}.npz") as z:
        right = z["P36_binary_mean"]
    if not (left.shape==right.shape==stored.shape and len(stored)==len(fold)):
        raise ValueError("Different comparison slices")
    for k in range(5):
        ix = fold==k
        z = combine({"P45_peer":left[ix],"P36_binary_mean":right[ix]},g[k])
        np.testing.assert_array_equal(z["P49"],stored[ix])
    return stored


def run(a):
    tag,study,root,dest = a.catalogue,a.study,a.root,a.dest
    src = tag.split("_")[0]
    weights = root if tag.endswith("_local") else a.weights
    fold,one = examples(src,study,root)
    with np.load(root/src/"meta.npz") as z:
        station,family = z["station"],z["family"]
    with np.load(root/src/"motion.npz") as z:
        sensor = z["acc"]
    def sample(i,d):
        return (*one(i,d),sensor[i],(station[i],family[i]))
    def load(k):
        rule = VoteStation(dest,tag,k)
        m = Station(Rules(dest/f"station_{tag}.json",tag,k),study,weights)
        return rule,m
    if a.row is not None:
        if a.seconds is None or not 0<=a.row<len(fold):
            raise ValueError("Select a valid record and one deadline")
        rule,model = load(int(fold[a.row]))
        out = rule.forecast(model,*sample(a.row,a.seconds))
        keys = ["mix","pool","P19_min","P36","P41","P45_peer","P36_binary_mean","P49"]
        print(json.dumps(dict(catalogue=tag,fold=rule.fold,seconds=a.seconds,
              specialist_fraction=rule.g,**{k:out[k] for k in keys}),indent=2,allow_nan=False))
        return
    if a.samples<=0 or a.seconds is not None:
        raise ValueError("Supply positive sample count and all three deadlines for timing")
    g = [VoteStation(dest,tag,k).g for k in range(5)]
    for stage in (["archive"] if tag.endswith("_local") else ["archive","prefix"]+
                  (["trigger"] if tag=="chile" else [])):
        stored = verify(root/tag,stage,fold,g)
        print(tag,"checked combination",stage,stored.size,flush=True)
        if stage!="trigger":
            expected = stored
    rng = np.random.default_rng(20049)
    logs = []
    for k in range(5):
        ids = rng.choice(np.flatnonzero(fold==k),a.samples,replace=False)
        start = perf_counter_ns()
        rule,model = load(k)
        setup_ms = (perf_counter_ns()-start)*1.e-6
        for j,d in enumerate(DURATIONS):
            rule.forecast(model,*sample(ids[0],d))
            for i in ids:
                data = sample(i,d)
                start = perf_counter_ns()
                out = rule.forecast(model,*data)
                duration = (perf_counter_ns()-start)*1.e-6
                err = abs(out["P49"]-expected[i,j])
                if not np.isfinite(err):
                    raise ArithmeticError("Nonfinite station decision")
                logs.append(dict(catalogue=tag,seconds=d,fold=k,row=i,load_ms=setup_ms,
                    elapsed_ms=duration,abs_error=err,mix=out["mix"],pool=out["pool"],
                    P49=out["P49"],reference_replay=expected[i,j]))
        print(tag,"P49 single-station",k,flush=True)
    df = pd.DataFrame(logs)
    df.to_csv(dest/f"vote_{tag}_timing.csv",index=False)
    print(df.groupby("seconds").agg(n=("row","size"),ms=("elapsed_ms","median"),
           p95=("elapsed_ms",lambda x:x.quantile(.95)),worst=("abs_error","max")).to_string())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("catalogue",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--row",type=int)
    p.add_argument("--seconds",type=int,choices=DURATIONS)
    p.add_argument("--samples",type=int,default=16)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(p.parse_args())
