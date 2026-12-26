"""P157. Reproduce P154, evaluate the pairwise controls and check decision changes."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from experiments import exchange_numeric as base
from experiments.frontier import wmed
from experiments.ird_fit import selected,signature
from experiments.ird_split import indices, read, split, REPEATS
from experiments.lattice_rule import RATIOS
from experiments.menu_covariance import METHODS
from experiments.menu_sampling import tables
from experiments.predictable_gains import Design
from experiments.edge_gains import gains as pair_gains, RULES
from experiments.predictable import NAMES
from experiments.projection import UniformBins


def trial(prob,sign,cut,y,train,cal,test,group,samples,seed,fold):
    oriented = sign*y
    lo,hi = oriented[train].min(),oriented[train].max()
    cutoff = np.quantile(oriented[train],cut)
    scale = (hi-lo)/10.
    t,yy = (cutoff-lo)/scale,(oriented-lo)/scale
    high = oriented>=cutoff
    if np.any(high!=(yy>=t)):
        raise ArithmeticError("Transformed cutoff broke a tie")

    def menu(idx):
        f = UniformBins(prob[1][idx,::sign],lower=-.05)
        r,h = [UniformBins(prob[i][idx,::sign],lower=-.05).quantile(.5) for i in (0,2)]
        p = f.quantile(.5)
        return f,np.column_stack((r,p,h,(p+h)*.5,wmed(f,t,RATIOS)))

    f,q = menu(cal)
    width = ((f.quantile(.9)-f.quantile(.1))/2.563).clip(.04,1.25)
    design = Design.from_bins(f,q,yy[cal],t)
    post = design.expected
    _,predict = menu(test)
    for budget,rep,i in samples:
        sel = cal[i]
        seq = group[sel]
        count = np.unique(seq).size
        gains,state = base.estimates(yy[sel],seq,q[i],width[i],t,post[i])
        extra,_ = tables(yy[sel],seq,np.ones(len(sel)),q[i,1],width[i],q[i],t,
                              [151,seed,fold,count,rep])
        new,_ = design.part(i).apply(q[i],yy[sel],t,seq,np.ones(len(sel)),
                                           [154,seed,fold,count,rep])
        np.testing.assert_allclose(new.pop("direct"),gains["P145_observed"],
                                   atol=1.e-10,rtol=1.e-9)
        np.testing.assert_allclose(new.pop("model"),gains["posterior"],
                                   atol=1.e-10,rtol=1.e-9)
        extra.update({"P153" if k=="main" else "P153_"+k:v for k,v in new.items()})
        pair,report = pair_gains(post[i],q[i],yy[sel],t,seq,np.ones(len(sel)),
                                 [154,seed,fold,count,rep])
        prior = {"direct":gains["P145_observed"], "supplied":gains["posterior"],
                 "half":new["half"], "plugin":new["plugin"]}
        for name,original in prior.items():
            np.testing.assert_allclose(pair.pop(name),original,atol=1.e-10,rtol=1.e-9)
        extra.update({"P156" if k=="pair" else "P156_"+k:v for k,v in pair.items()})
        if count==len(sel):
            for key in ("observed","half","product"):
                ref = "crossed" if key=="product" else key
                np.testing.assert_allclose(extra["P150_"+key],gains["P145_"+ref],
                                           rtol=1.e-9,atol=1.e-10)
        info = dict(cut=cut,direction="high" if sign>0 else "low",budget=budget,
                    replicate=rep,n=len(test),n_high=high[test].sum(),
                    cal=len(sel),cal_groups=count,cal_high=high[sel].sum(),
                    ordinary=state["ordinary"],high=state["high"],single=state["single"])
        results = measure({**gains,**extra},yy[test],high[test],predict)
        yield [dict(**info,**row) for row in results],[dict(**info,**v) for v in report]


def measure(est,y,high,q):
    """Ordered-pair MSE includes the diagonal. Check decisions in prediction space."""
    truth = base.observed(y,high,q)
    primary = base.readout(q,q[:,0],base.select(est["P156"]))
    for item in base.assess(est,y,high,q):
        name = item["method"]
        pair = (np.nan,np.nan)
        if name in est:
            pair = 2.*np.var((est[name]-truth)/10.,axis=1)
            other = base.readout(q,q[:,0],base.select(est[name]))
        else:
            other = q[:,base.FIXED.index(name)]
        changed = float(np.any(np.abs(primary-other)>1.e-9))
        yield dict(**item,pairs=pair[0],pairs_high=pair[1],changed=changed)


ADDED = ["pairs","pairs_high","changed"]


def aggregate(z):
    data = base.scores(z)
    keys = base.TASK+["cut","budget","method"]
    panels = []
    for label,rows in (("all",z),("absent",z[z.cal_high==0])):
        counts = rows.groupby(keys)[ADDED].mean().reset_index()
        panels.append(counts.assign(calibration=label))
    out = data.merge(pd.concat(panels),on=keys+["calibration"],how="left",validate="1:1")
    if out.changed.isna().any():
        raise ArithmeticError("Missing pairwise diagnostics")
    return out


def run(row,root):
    frame = read(root,row.dataset)
    x,y = frame.iloc[:,1:].to_numpy("f4"),frame.iloc[:,0].to_numpy(float)
    scores,logs = [],[]
    for seed in REPEATS:
        folds,group = split(x,seed)
        for j in range(5):
            tr,va,te = indices(folds,j)
            path = root/"forecasts"/row.dataset/f"r{seed}_f{j}.npz"
            with np.load(path) as z:
                if (z["digest"].item()!=signature(x,y,tr,va,te,seed,j)
                        or float(z["low"])!=y[tr].min() or float(z["high"])!=y[tr].max()):
                    raise ValueError("Incompatible forecast input")
                prob = [z[k] for k in base.FIXED]
                if any(a.shape!=(len(x),101) for a in prob):
                    raise ValueError("Wrong forest grid")
            meta = dict(dataset=row.dataset,family=row.family,seed=seed,fold=j)
            samples = list(base.panels(group[va],seed,j))
            for sign in (1,-1):
                for cut in base.TARGETS:
                    for a,b in trial(prob,sign,cut,y,tr,va,te,group,samples,seed,j):
                        scores.extend({**meta,**item} for item in a)
                        logs.extend({**meta,**item} for item in b)
    z = pd.DataFrame(scores)
    n = 9+len(METHODS)+len(NAMES)-2+len(RULES)-4
    counts = z.groupby(["budget","method","seed","cut","direction"])
    if (len(counts)!=3*n*2*2*2 or len(z)!=n*17*2*2*2*5
            or any(len(v)!=5*(1 if k[0]=="full" else 8)
                   or v.n.sum()!=row.rows*(1 if k[0]=="full" else 8)
                   for k,v in counts)):
        raise ValueError("Unbalanced task evaluation")
    return z,pd.DataFrame(logs)


def direct(z):
    """Matched directions, requiring both conditional MAEs to be defined."""
    rows = []
    for key,v in z.groupby(base.CONDITIONS):
        a = v[v.method=="P156"].set_index(base.TASK).sort_index()
        for name,m in v.groupby("method"):
            b = m.set_index(base.TASK).sort_index()
            pd.testing.assert_index_equal(a.index,b.index)
            valid = a.tail_mae.notna()&b.tail_mae.notna()
            gain = (a.mae<=b.mae)&(a.tail_mae<b.tail_mae)
            loss = (a.mae>=b.mae)&(a.tail_mae>b.tail_mae)
            out = dict(**dict(zip(base.CONDITIONS,key)),reference=name,
                       wins=gain.sum(),losses=loss.sum(),valid=valid.sum(),
                       family_win=base.balanced(gain,valid),family_loss=base.balanced(loss,valid))
            for metric in ("mae","tail_mae","mse","mse_high","pairs","pairs_high"):
                delta = a[metric]-b[metric]
                out.update({metric+"_n":delta.count(),metric+"_delta":delta.mean(),
                            metric+"_win":(delta<0.).sum(),metric+"_loss":(delta>0.).sum()})
            rows.append(out)
    return pd.DataFrame(rows)


def leave_out(totals):
    """Drop both orientations together. Compare equally weighted task directions."""
    rows = []
    for key,v in totals[totals.calibration=="all"].groupby(["cut","budget"]):
        for name in sorted(v.dataset.unique()):
            z = v[v.dataset!=name].groupby("method")
            summary = z[["mse","mse_high","mae","tail_mae","pass_both","pairs","pairs_high"]].mean()
            for ref in ("P145","P150","P153","posterior","P145_observed","P153_plugin","P153_half",
                        "P156_scalar","P156_reference","P156_unguarded"):
                delta = summary.loc["P156"]-summary.loc[ref]
                rows.append(dict(cut=key[0],budget=key[1],omitted=name,reference=ref,
                                 **{"d_"+k:x for k,x in delta.items()}))
    return pd.DataFrame(rows)


def main(root,dest):
    torch.set_num_threads(1)
    dest.mkdir(parents=True,exist_ok=True)
    start = monotonic()
    scores,logs = [],[]
    with threadpool_limits(1):
        tasks = selected(root)
        if len(tasks)!=28:
            raise ValueError("Expected 28 tasks")
        for row in tasks:
            s,d = run(row,root)
            scores.append(s)
            logs.append(d)
            print(row.dataset,len(s),len(d),round(monotonic()-start,2),flush=True)
    z = pd.concat(scores,ignore_index=True)
    logs = pd.concat(logs,ignore_index=True)
    z.to_csv(dest/"draws.csv",index=False,float_format="%.15g")
    logs.to_csv(dest/"checks.csv",index=False,float_format="%.15g")
    totals = aggregate(z)
    for (cut,size),part in totals.groupby(["cut","budget"]):
        part.to_csv(dest/f"tasks_{round(100*cut)}_{size}.csv",index=False,float_format="%.12g")
    stats = logs.groupby(["cut","budget","endpoint","variant"]).agg(
        draws=("groups","size"),mean_groups=("groups","mean"),max_gap=("max_gap","max"),
        decisions=("groups","sum"),rejected=("rejected","sum"),inconsistency=("pair_inconsistency","mean"),
        weight=("pair_weight","mean"),moved=("correction","mean"))
    stats["rejected_fraction"] = stats.rejected / stats.decisions
    stats.to_csv(dest/"precision.csv",float_format="%.12g")
    leave_out(totals).to_csv(dest/"leave.csv",index=False,float_format="%.12g")
    group = base.CONDITIONS+["method"]
    more = totals.groupby(group)[ADDED].mean().reset_index()
    comparison = base.compare(totals).merge(more,on=group,validate="1:1")
    comparison.to_csv(dest/"summary.csv",index=False,float_format="%.12g")
    direct(totals).to_csv(dest/"direct.csv",index=False,float_format="%.12g")
    print(comparison.query("cut==.95 and calibration=='all' and budget=='32'")[
        ["method","passes","both","pairs","pairs_high","mae","tail_mae","changed"]].to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path(".cache/ird"))
    parser.add_argument("--dest",type=Path,default=Path("results/edge_numeric"))
    args = parser.parse_args()
    main(args.root,args.dest)
