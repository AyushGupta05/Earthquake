"""Six, nine and fifteen free-model controls for the two strict local benchmarks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.blend import act
from experiments.decision import CUTOFF
from experiments.local_fit import EXTRA,PRIMARY
from experiments.metrics import metadata
from experiments.moment_audit import evidence,predict
from experiments.moment_checks import compare
from experiments.rank_budget import budget,competitive
from experiments.moment_audit import KNOTS
from experiments.projection import UniformBins
from experiments.replay import median
from experiments.residual import weighted


def read_block(folder,f,seeds,ix):
    out = np.zeros((len(ix),3,101),dtype="f4")
    for s in seeds:
        with np.load(folder/"mix"/f"f{f}_s{s}.npz") as m:
            if not np.array_equal(m["idx"],ix):
                raise ValueError("Fold indices or panel changed")
            out += m["pmf"]
    return out


def arms(folder,fold,y,t):
    """Keep the same privileged first three-seed model, rotate four disjoint extra triplets."""
    out = {"mix":np.full((len(y),3),np.nan)}
    blocks = [EXTRA[i:i+3] for i in range(0,len(EXTRA),3)]
    if len(blocks)!=4 or len(set(PRIMARY+EXTRA))!=15:
        raise ValueError("Need 15 different seeds")
    for f in range(5):
        te = np.flatnonzero(fold==f)
        with np.load(folder/"pricing"/f"panel{f}.npz") as a:
            panel,w,r = a["ix"],a["weight"],a["r"].astype(float)
        if (fold[panel]==f).any():
            raise ValueError("Test examples in a pricing panel")
        ix = np.r_[te,panel]
        tr = slice(len(te),len(ix))
        first = read_block(folder,f,PRIMARY,ix)
        base = median((first/3.).astype("f2")).astype(float)
        if not np.array_equal(base[tr],r):
            raise ValueError("Reference changed")
        out["mix"][te] = base[:len(te)]
        block = [read_block(folder,f,seeds,ix) for seeds in blocks]
        for i,a in enumerate(block):
            b = block[(i+1)%len(block)]
            for j in range(3):
                def write(name,values):
                    key = name+f"_{i}"
                    if key not in out:
                        out[key] = np.full((len(y),3),np.nan)
                    out[key][te,j] = values
                pa = (a[:,j]/3.).astype("f2")
                pb = (b[:len(te),j]/3.).astype("f2")
                coord = UniformBins(pa[tr])
                info = evidence(y[panel],r[:,j],t,coord,w)
                sol = info.fit("joint")
                moments,rates = info.bounds("joint")
                ranked = competitive(budget(KNOTS,moments,info.mass,.25),rates)
                u = UniformBins(pa[:len(te)])
                v = UniformBins(pb)
                rr = base[:len(te),j]
                write("free6",median(((first[:len(te),j]+a[:len(te),j])/6.).astype("f2")))
                write("free9",median(((first[:len(te),j]+a[:len(te),j]+b[:len(te),j])/9.).astype("f2")))
                aa = weighted(u,t,3.)
                write("free_P7",.5*(rr+aa))
                write("free_P8",predict(u,rr,t,{"joint":sol})["joint"])
                write("free_P10",predict(u,rr,t,{"joint":ranked})["joint"])
                write("free_P9",act(rr,aa,weighted(v,t,3.)))
        print(folder,"free control",f,flush=True)
        del block,a,b,first
    return out


def run(cat,root,dest):
    src = cat.split("_")[0]
    y,fold,ev,seq = metadata(root/src,src,full=src!="ceed")
    folder = root/cat
    t = CUTOFF[cat]
    pts = arms(folder,fold,y,t)
    with np.load(folder/"ordered_full.npz") as z:
        if not np.array_equal(pts["mix"],z["mix"]):
            raise ValueError("Inconsistent baseline")
        pts.update({k:z[k] for k in ("P7","free15")})
    with np.load(folder/"moment_static.npz") as z:
        pts["P8"] = z["joint"]
    with np.load(folder/"blend.npz") as z:
        pts["P9"] = z["P9"]
    with np.load(folder/"rank_static.npz") as z:
        pts["P10"] = z["P10"]
    np.savez(folder/"matched.npz",**pts)
    rows = []
    for k,x in pts.items():
        rows.extend(compare(y,ev,seq,t,cat,k,x,pts["mix"],"mix"))
    for k,count in (("P7",6),("P8",6),("P9",9),("P10",6)):
        for ref in (f"free{count}",f"free_{k}"):
            for i in range(4):
                name = ref+f"_{i}"
                rows.extend(compare(y,ev,seq,t,cat,k,pts[k],pts[name],name))
        rows.extend(compare(y,ev,seq,t,cat,k,pts[k],pts["free15"],"free15"))
    result = pd.DataFrame(rows)
    result.to_csv(dest/f"matched_{cat}.csv",index=False,float_format="%.12g")
    detail = result[result.method.isin(["P7","P8","P9","P10"])&result.reference.str.startswith("free")]
    detail = detail.assign(control=detail.reference.str.replace(r"_[0-3]$","",regex=True))
    table = detail.groupby(["method","seconds","control"]).agg(
        panels=("reference","size"),lower_MAE=("d_MAE","min"),upper_MAE=("d_MAE","max"),
        mean_MAE=("d_MAE","mean"),lower_tail=("d_tail","min"),upper_tail=("d_tail","max"),
        mean_tail=("d_tail","mean")).reset_index()
    table.to_csv(dest/f"matched_range_{cat}.csv",index=False,float_format="%.12g")
    print(table[table.control.isin(["free6","free9"])].round(6).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=("geofon_local","ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    for cat in a.catalogues:
        run(cat,a.root,a.dest)
