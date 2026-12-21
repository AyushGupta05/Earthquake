"""P147. Estimate risk contrasts and select point forecasts on 28 numeric tasks."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.exchange_policy import rates
from experiments.exchange_risk import profile, table
from experiments.frontier import wmed
from experiments.ird_fit import selected, signature
from experiments.ird_split import indices, read, split, REPEATS
from experiments.lattice_rule import RATIOS
from experiments.ordered_pool import choose, readout
from experiments.projection import UniformBins


FIXED = ("reference","pool","homogeneous")
TARGETS = (.95,.99)
CONDITIONS = ["cut","budget","calibration"]
TASK = ["dataset","family","direction"]


def panels(seq,seed,fold):
    """Nested group samples. Reuse the same row order for each direction and cut."""
    groups = np.unique(seq)
    if not len(groups):
        raise ValueError("Empty calibration fold")
    for i in range(8):
        order = np.random.default_rng([147,seed,fold,i]).permutation(groups)
        for k in (32,128):
            mask = np.isin(seq,order[:k])
            yield str(k),i,np.flatnonzero(mask)
    yield "full",0,np.arange(len(seq))


def posterior(f,actions,t):
    """Expected gain in absolute error and its high-label part for every trial."""
    ft,area = f.prob(t),f.integral(t)
    loss = []
    empty = np.all((f.p==0.)|((f.lower+f.width*(np.arange(f.k)+1))<=t),axis=1)
    for x in actions.T:
        diff = x-t
        total = 2.*(f.integral(x)-area)-diff
        high = np.where(x<t,-(1.-ft)*diff,total-ft*diff)
        # Exact zeros allow the original no-high fallback, even for sparse bins.
        high[empty] = 0.
        loss.append([total,high])
    vals = np.array(loss).transpose(2,1,0)
    return vals[:,:,[0]]-vals


def observed(y,high,q):
    loss = abs(q-y[:,None])
    g = loss[:,[0]]-loss
    return np.stack([g.mean(0),(g*high[:,None]).mean(0)])


def estimates(y,seq,q,width,t,expected):
    """One fixed menu, one independent calibration sample and no test labels."""
    levels = t+np.arange(-2.,.01,.5)
    k = np.unique(seq).size
    w = np.full(len(y),k/len(y))
    cell = table(y,w,seq,q[:,1],width,q[:,0],q,levels)
    stats = profile([cell],levels)
    result = {k:cell.at(a,b) for k,(a,b) in rates(stats).items()}
    result["posterior"] = expected.mean(0)
    np.testing.assert_allclose(result["P145_observed"],observed(y,y>=t,q),
                               rtol=1.e-11,atol=1.e-11)
    return result,stats


def select(g):
    if (g.ndim!=2 or g.shape[0]!=2 or not np.isfinite(g).all()
            or np.any(g[:,0])):
        raise ValueError("Invalid contrast matrix")
    if not np.any(g[1]):
        i = int(np.argmax(g[0]))
        return i,i,0.
    return choose(-g,np.zeros(2),True)


def assess(est,y,high,q):
    """Return unnormalized error totals and mean squared gain discrepancies."""
    target = observed(y,high,q)
    rules = {k:select(v) for k,v in est.items()}
    rules.update({k:(j,j,0.) for j,k in enumerate(FIXED)})
    for key,rule in rules.items():
        action = readout(q,q[:,0],rule)
        loss = abs(action-y)/10.
        err = np.full(2,np.nan)
        if key in est:
            err = np.mean(((target-est[key])[:,1:]/10.)**2,axis=1)
        yield dict(method=key,loss=loss.sum(),tail=loss[high].sum(),
                   mse=err[0],mse_high=err[1])


def trial(prob,sign,cutoff,y,train,cal,test,group,samples):
    oriented = sign*y
    lo,hi = oriented[train].min(),oriented[train].max()
    cutoff_raw = np.quantile(oriented[train],cutoff)
    scale = (hi-lo)/10.
    t = (cutoff_raw-lo)/scale
    yy = (oriented-lo)/scale
    high = oriented>=cutoff_raw
    if np.any(high!=(yy>=t)):
        raise ArithmeticError("Transformed cutoff broke a tie")
    def menu(idx):
        f = UniformBins(prob[1][idx,::sign],lower=-.05)
        r,h = [UniformBins(prob[i][idx,::sign],lower=-.05).quantile(.5) for i in (0,2)]
        p = f.quantile(.5)
        q = np.column_stack((r,p,h,(p+h)*.5,wmed(f,t,RATIOS)))
        return f,q
    f,q = menu(cal)
    width = ((f.quantile(.9)-f.quantile(.1))/2.563).clip(.04,1.25)
    post = posterior(f,q,t)
    _,predict = menu(test)
    for budget,rep,i in samples:
        sel = cal[i]
        est,stats = estimates(yy[sel],group[sel],q[i],width[i],t,post[i])
        for score in assess(est,yy[test],high[test],predict):
            yield dict(cut=cutoff,direction="high" if sign>0 else "low",budget=budget,
                       replicate=rep,n=len(test),n_high=high[test].sum(),
                       cal=len(sel),cal_groups=np.unique(group[sel]).size,
                       cal_high=high[sel].sum(),ordinary=stats["ordinary"],
                       high=stats["high"],single=stats["single"],**score)


def run(row,root):
    frame = read(root,row.dataset)
    x,y = frame.iloc[:,1:].to_numpy("f4"),frame.iloc[:,0].to_numpy(float)
    for seed in REPEATS:
        folds,group = split(x,seed)
        for j in range(5):
            tr,va,te = indices(folds,j)
            path = root/"forecasts"/row.dataset/f"r{seed}_f{j}.npz"
            with np.load(path) as z:
                if (z["digest"].item()!=signature(x,y,tr,va,te,seed,j)
                        or float(z["low"])!=y[tr].min() or float(z["high"])!=y[tr].max()):
                    raise ValueError("Incompatible forecast input")
                prob = [z[k] for k in FIXED]
                if any(a.shape!=(len(x),101) for a in prob):
                    raise ValueError("Wrong forest grid")
            samples = list(panels(group[va],seed,j))
            for sign in (1,-1):
                for cut in TARGETS:
                    for r in trial(prob,sign,cut,y,tr,va,te,group,samples):
                        yield dict(dataset=row.dataset,family=row.family,seed=seed,fold=j,**r)


def pool(z):
    """Pool errors by record within a task. Weight each MSE panel equally."""
    out = dict(draws=len(z),n=z.n.sum(),n_high=z.n_high.sum(),
               missing=(z.cal_high==0).sum(),cal_groups=z.cal_groups.mean(),
               ordinary=z.ordinary.mean(),high=z.high.mean(),single=z.single.mean(),
               mse=z.mse.mean(),mse_high=z.mse_high.mean(),
               mae=z.loss.sum()/z.n.sum(),tail_mae=(z["tail"].sum()/z.n_high.sum()
                                                  if z.n_high.sum() else np.nan))
    for seed in REPEATS:
        a = z[z.seed==seed]
        out["mean_"+str(seed)] = a.loss.sum()/a.n.sum() if len(a) else np.nan
        out["tail_"+str(seed)] = a["tail"].sum()/a.n_high.sum() if a.n_high.sum() else np.nan
    return out


def scores(z):
    keys = TASK+CONDITIONS
    rows = []
    for label,frame in (("all",z),("absent",z[z.cal_high==0])):
        for info,v in frame.groupby(TASK+["cut","budget","method"]):
            name,fam,side,cut,size,method = info
            rows.append(dict(dataset=name,family=fam,direction=side,cut=cut,budget=size,
                             method=method,calibration=label,**pool(v)))
    out = pd.DataFrame(rows)
    base = out[out.method=="reference"].set_index(keys)
    u = base.loc[pd.MultiIndex.from_frame(out[keys])].reset_index(drop=True)
    out["d_mae"] = out.mae-u.mae
    out["d_high"] = out.tail_mae-u.tail_mae
    out["pass_both"] = (out.d_mae<=0.)&(out.d_high<0.)
    both,valid = True,True
    for seed in REPEATS:
        ordinary,high = "mean_"+str(seed),"tail_"+str(seed)
        both &= (out[ordinary]<=u[ordinary])&(out[high]<u[high])
        valid &= u[high].notna()
    out["repeat_pass"] = both
    out["repeat_valid"] = valid
    return out


def balanced(values,valid):
    return values[valid].groupby(level="family").mean().mean()


def compare(data):
    rows = []
    for key,x in data.groupby(CONDITIONS):
        methods = {k:g.set_index(TASK).sort_index() for k,g in x.groupby("method")}
        for name,g in methods.items():
            common = dict(zip(CONDITIONS,key))
            stats = dict(**common,method=name,directions=len(g),high_directions=g.tail_mae.count(),
                         passes=g.pass_both.sum(),both=g.repeat_pass.sum(),
                         both_support=g.repeat_valid.sum(),families=g.index.unique("family").size)
            for col in ("mae","tail_mae","d_mae","d_high","mse","mse_high",
                        "ordinary","high","single"):
                stats[col] = g[col].mean()
                stats["family_"+col] = g[col].groupby(level="family").mean().mean()
            valid = g.tail_mae.notna()
            stats["family_pass_both"] = balanced(g.pass_both,valid)
            stats["family_repeat_pass"] = balanced(g.repeat_pass,g.repeat_valid)
            stats["high_families"] = g[valid].index.unique("family").size
            for label,base in (("obs","P145_observed"),("cross","P145_crossed")):
                ref = methods[base]
                pd.testing.assert_index_equal(g.index,ref.index)
                for col in ("mse","mse_high","mae","tail_mae"):
                    delta = g[col]-ref[col]
                    for name2,v in (("wins",delta<0.),("losses",delta>0.)):
                        tag = f"{label}_{col}_{name2}"
                        stats[tag] = v.sum()
                        stats["family_"+tag] = balanced(v,delta.notna())
                    stats[f"{label}_{col}_n"] = delta.count()
                for name2,v in (("passes",(g.mae<=ref.mae)&(g.tail_mae<ref.tail_mae)),
                                ("losses",(g.mae>=ref.mae)&(g.tail_mae>ref.tail_mae))):
                    stats[label+"_"+name2] = v.sum()
                    stats["family_"+label+"_"+name2] = balanced(v,valid&ref.tail_mae.notna())
            rows.append(stats)
    return pd.DataFrame(rows)


def main(a):
    torch.set_num_threads(1)
    a.dest.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    with threadpool_limits(limits=1):
        source = selected(a.root)
        if len(source)!=28:
            raise ValueError("Expected 28 tasks")
        frames = []
        for row in source:
            z = pd.DataFrame(run(row,a.root))
            counts = z.groupby(["budget","method","seed","cut","direction"])
            if (len(counts)!=3*9*2*2*2 or len(z)!=9*17*2*2*2*5
                    or any(len(v)!=5*(1 if k[0]=="full" else 8)
                           or v.n.sum()!=row.rows*(1 if k[0]=="full" else 8)
                           for k,v in counts)):
                raise ValueError("Unbalanced task evaluation")
            frames.append(z)
            print(row.dataset,len(z),round(time.monotonic()-start,2),flush=True)
    all_rows = pd.concat(frames,ignore_index=True)
    all_rows.to_csv(a.dest/"draws.csv",index=False,float_format="%.15g")
    totals = scores(all_rows)
    for (cut,size),part in totals.groupby(["cut","budget"]):
        part.to_csv(a.dest/f"tasks_{round(100*cut)}_{size}.csv",index=False,float_format="%.12g")
    comparison = compare(totals)
    comparison.to_csv(a.dest/"summary.csv",index=False,float_format="%.12g")
    print(comparison.query("cut==.95 and calibration=='all' and budget=='32'")[
        ["method","passes","both","mse","mse_high","mae","tail_mae","obs_passes","cross_passes"]])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(".cache/ird"))
    parser.add_argument("--dest",type=Path,default=Path("results/exchange_numeric"))
    main(parser.parse_args())
