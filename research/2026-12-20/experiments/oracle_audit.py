"""P29. Compute an outer envelope and feasible witnesses for each test-time oracle."""
import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.blend_oracle import compress
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.frontier import wmed
from experiments.lattice_rule import RATIOS
from experiments.metrics import metadata
from experiments.price_frontier import enrich,target
from experiments.projection import UniformBins
from experiments.replay import DURATIONS,median
from experiments.replay_identity import file_id
from experiments.screen import HEADS,read


SETS = {"three":("mix",),"bank":(*HEADS,"pool"),"free":("mix","free15")}
LEVELS = (.30,.40,.60,.70)


def candidates(post,ref,t,kind):
    if kind not in SETS or any(name not in post for name in SETS[kind] if name!="pool"):
        raise ValueError("Missing or unknown heads")
    a = [ref,ref-.25,ref+.25]
    names = ["ref","minus","plus"]
    for h in SETS[kind]:
        p = np.mean([post[k] for k in HEADS],axis=0,dtype=float) if h=="pool" else post[h]
        f = UniformBins(p)
        a.append(wmed(f,t,RATIOS))
        names.extend(f"{h}_w{s:g}" for s in RATIOS)
        for q in LEVELS:
            a.append(f.quantile(q))
            names.append(f"{h}_q{q:g}")
    return np.column_stack(a),names


def solve(heads,y,t,ref,j,kind,budget,maxiter):
    columns = []
    def batches():
        for first in range(0,len(y),4096):
            b = slice(first,first+4096)
            post = {k:v[b,j] for k,v in heads.items() if k in SETS[kind]}
            x,names = candidates(post,ref[b],t,kind)
            if first==0:
                columns.extend(names)
            yield x,y[b],y[b]>=t
    m,x = compress(batches())
    cost = m.costs(x)
    if not np.allclose(cost[:,0],0.,atol=1.e-10):
        raise ArithmeticError("First column is not the reference")
    result = enrich(m,x,budget,maxiter)
    return dict(names=np.asarray(columns),weights=result.weights,edge=result.edge,
        risk=result.risk,bounds=result.bounds,pure=cost,n=m.n,high=m.high,
        crossing=len(x),crossing_high=m.crosses_high,queries=result.queries,
        calls=result.calls,limited=result.limited,gap=result.price_error())


def run(tag,root,dest,sets,budget,maxiter):
    src = tag.split("_")[0]
    if "free" in sets and not tag.endswith("_local"):
        raise ValueError("No 15-free predictions in this archive")
    folder = root/tag
    names = tuple(dict.fromkeys(k for key in sets for k in SETS[key] if k!="pool"))
    heads = read(folder,names)
    t = CUTOFF[tag]
    y,_,_,_ = metadata(root/src,src,full=src!="ceed")
    ref = median(heads["mix"]).astype(float)
    stamps = {h:file_id(folder/(h+"_identity.npy")) for h in heads}
    sources = ["oracle_audit","blend_oracle","price_frontier","frontier","lattice_rule","projection"]
    checks = [file_id(Path(__file__).with_name(k+".py")) for k in sources]
    reports = []
    cache = root/tag/"oracles"
    cache.mkdir(exist_ok=True)
    for kind in sets:
        records,supports = [],[]
        for j,d in enumerate(DURATIONS):
            label = f"{kind}_{d}"
            path = cache/(label+".npz")
            stamp = sha256((repr((tag,d,t,kind,budget,maxiter,checks,
                    [(k,stamps[k]) for k in SETS[kind] if k!="pool"]))+
                    sha256(y.tobytes()).hexdigest()).encode()).hexdigest()
            if path.exists():
                with np.load(path) as z:
                    if str(z["inputs"])!=stamp:
                        raise ValueError("Oracle signature has changed")
                    out = dict(z)
            else:
                clock = time.monotonic()
                out = solve(heads,y,t,ref[:,j],j,kind,budget,maxiter)
                out["elapsed"] = time.monotonic()-clock
                save(cache,label,inputs=stamp,**out)
            note = dict(catalogue=tag,seconds=d,rival=kind)
            gap = out["gap"]
            report = dict(**note,**{k:float(out[k]) for k in ("n","high","crossing","crossing_high",
                "queries","calls","limited","elapsed")},experts=len(out["names"]),
                actions=len(out["weights"]),mean_gap=gap[0],high_gap=gap[-1],
                peak=gap.max(),target_ratio=np.max(gap/target(out["edge"])))
            reports.append(report)
            for i,v in enumerate(out["weights"]):
                records.append(dict(**note,index=i,d_MAE=out["risk"][0,i],d_tail=out["risk"][1,i],
                     **{k:q for k,q in zip(out["names"],v)}))
            for j0,(s,l,g) in enumerate(zip(out["edge"],out["bounds"],gap)):
                supports.append(dict(**note,index=j0,price=s,lower=l,gap=g))
            print(tag,kind,d,report["calls"],round(report["elapsed"],1),
                  round(report["target_ratio"],4),flush=True)
        pd.DataFrame(records).to_csv(dest/f"oracle_{tag}_{kind}_mixtures.csv",index=False)
        pd.DataFrame(supports).to_csv(dest/f"oracle_{tag}_{kind}_bounds.csv",index=False)
        pd.DataFrame([v for v in reports if v["rival"]==kind]).to_csv(
            dest/f"oracle_{tag}_{kind}_run.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--sets",nargs="+",choices=tuple(SETS),default=["three","bank"])
    p.add_argument("--budget",type=int,default=30)
    p.add_argument("--maxiter",type=int,default=36)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.sets,a.budget,a.maxiter)
