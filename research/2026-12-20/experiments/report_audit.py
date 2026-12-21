"""P75. Stress calculations, invalid as inference on the reused research samples."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.report_evidence import STAKES,combined_folds,clusters,signed,solve


def diagnostic(r,q,y,membership,scores,t,folds=None):
    """One fixed design. The cross-fit sensitivity uses an ex ante displacement cap."""
    g = clusters(membership)
    if folds is not None:
        if len(folds)!=len(g) or not np.array_equal(np.unique(folds),np.arange(5)):
            raise ValueError("Five outer folds are required")
        if len(np.unique(np.column_stack((g,folds)),axis=0))!=g.max()+1:
            raise ValueError("A cluster overlaps two folds")
        if np.max(np.abs(q-r))>12.:
            raise ValueError("Cross-fit sensitivity requires displacements at most 12")
    for threshold in (None,t):
        d,b = signed(r,q,y,threshold)
        label = "all" if threshold is None else "high"
        z = np.ones(len(y),bool) if threshold is None else y>=threshold
        meta = dict(endpoint=label,records=int(z.sum()),clusters=len(np.unique(g[z])),
                    total_clusters=int(g.max()+1))
        answer = solve(g,d,b,scores)
        yield dict(**meta,scope="single_design",**answer.combined())
        if folds is None:
            continue
        rate = STAKES/(12.*np.bincount(g).max())
        parts = []
        for f in range(5):
            ix = folds==f
            families = {key:a[ix] for key,a in scores.items()}
            parts.append(solve(g[ix],d[ix],b[ix],families,common=rate))
        yield dict(**meta,scope="cross_fit",**combined_folds(parts))


def original(root,tag,stage):
    from experiments.decision import CUTOFF
    from experiments.ledger import context
    from experiments.stopping_users import inputs
    ctx = context(tag,root)
    t = CUTOFF[tag]
    r,bank,scores = inputs(root,tag,t,stage)
    name = "P69" if stage.startswith("three-") else "P58"
    return diagnostic(r,bank[name],ctx["y"],ctx["seq"],scores,t,ctx["fold"])


def later(root,region,dest):
    from experiments.forward_predict import verify_npz
    from experiments.replay import median
    from experiments.stopping_users import features,scores
    from experiments.transport_data import signature

    folder = root/"next"/region
    cache = folder/"chronological"
    stem = f"forward_{region}_fold0"
    sig = signature(folder)
    if set(pd.read_csv(dest/"forward_inputs.csv").query("region==@region").sha256)!={sig}:
        raise ValueError("Different forward inputs")
    with np.load(folder/"meta.npz") as z:
        y,g,w = z["mag"].astype(float),z["cluster"],z["weight"]
    if not np.all(w==1):
        raise ValueError("Expected unit weights in the 2024-25 archive")
    with np.load(cache/(stem+"_heads.npz")) as z:
        if str(z["data"])!=sig:
            raise ValueError("Input identity mismatch")
        pmf = z["mix"]
        token = str(z["model"])
    values = verify_npz(cache,stem+"_values",sig,token)
    np.testing.assert_array_equal(values["mix"],median(pmf))
    r = values["mix"].astype(float)
    return diagnostic(r,values["P58"],y,g,scores(r,*features(pmf,5.)),5.)


def simulate(seed=7503,n=500):
    rng = np.random.default_rng(seed)
    # One shared Rademacher outcome per cluster. The number of stations
    # varies independently of the response. Score ranks are fixed in advance.
    group = np.repeat(np.arange(80),1+np.arange(80)%10)
    score = rng.integers(0,6,size=(len(group),2))
    direction = np.where(score[:,0]>2,0,1)
    s = {"one":score}
    for kind,prob in [("boundary",.5),("weak",.58),("strong",.85),
                      ("rare",.85),("adverse_user",1.)]:
        records = []
        # Shared fixed outcomes allow an exact binomial check for the
        # constant-cost null. Random deadline effects exercise the sweep.
        for _ in range(n if kind!="adverse_user" else 1):
            sign = 1.-2.*(rng.random(80)<prob)
            if kind=="rare":
                sign *= rng.random(80)<.05
            amp = rng.uniform(.6,1.,size=(len(group),3))
            d = sign[group,None]*amp
            if kind=="adverse_user":
                d = np.full_like(amp,-1.)
                d[np.arange(len(group)),direction] = .25
                amp = np.ones_like(d)
            for dependence,g in (("cluster",group),("invalid_rows",np.arange(len(group)))):
                result = solve(g,d,amp.max(1),s).combined()
                records.append(dict(case=kind,grouping=dependence,**result))
        df = pd.DataFrame(records)
        for key,part in df.groupby("grouping"):
            yield dict(case=kind,grouping=key,repeats=len(part),
                pass_fixed=int((part.worst_fixed>=np.log(20)).sum()),
                pass_all=int((part.adaptive_low>=np.log(20)).sum()),
                med_low=float(part.adaptive_low.median()),med_high=float(part.adaptive_high.median()),
                largest_gap=float((part.adaptive_high-part.adaptive_low).max()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True,choices=["prefix","pilot","three-prefix",
                      "three-pilot","full","three-full","archive","later","simulation"])
    parser.add_argument("--root",type=Path,default=Path(".cache"))
    parser.add_argument("--dest",type=Path,default=Path("results"))
    parser.add_argument("tags",nargs="*")
    a = parser.parse_args()
    folder = a.dest/"evidence"/a.stage
    folder.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if a.stage=="simulation":
            df = pd.DataFrame(simulate())
            df.to_csv(folder/"cases.csv",index=False)
            print(df.to_string(index=False))
        elif not a.tags:
            parser.error("A catalogue is required")
        for tag in a.tags:
            if a.stage=="later":
                if tag not in ("nc","sc"):
                    raise ValueError("Use nc or sc")
                values = later(a.root,tag,a.dest)
            else:
                values = original(a.root,tag,a.stage)
            rows = []
            for v in values:
                rows.append(dict(catalogue=tag,stage=a.stage,**v))
                print(tag,v["endpoint"],v["scope"],v["adaptive_low"],flush=True)
            pd.DataFrame(rows).to_csv(folder/(tag+".csv"),index=False)
