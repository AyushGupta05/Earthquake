"""Exploratory, fold-internal selection on previously scored prediction banks."""
from __future__ import annotations

from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from experiments import decision_diagnostics as source
from experiments.direction_information import centered_log
from experiments.direction_segments import BASELINES, DEST, TREE


DIRECTIONS = ("P274","P248","P274_crps","P268")
GRID = np.array([0.,.01,.025,.05,.10,.20,.40,.60,.80,1.])
CRITERIA = ("tail","relative","student","information")
GAMMAS = (.05,0.)
REPEATS = 10


def block_index(groups, folds):
    """Ensure that each sequence belongs to only one original held-out fold."""
    _, start, ix = np.unique(groups,return_index=True,return_inverse=True)
    ix = ix.reshape(-1)
    owner = folds[start]
    if not np.array_equal(folds,owner[ix]):
        raise ValueError("Shared sequence across original fits")
    return ix,owner


def partitions(tag,owner,rep,chronological=False):
    """The returned indices are *blocks*. The first entry always fits the rule."""
    if chronological:
        if len(np.unique(owner))!=1 or rep or len(owner)<2:
            raise ValueError("Need one ordered held period")
        ind = np.arange(len(owner))
        k = len(ind)//2
        yield ind[:k],ind[k:]
        return
    for fold in np.unique(owner):
        rng = np.random.default_rng(np.random.SeedSequence([261227,rep,int(fold),*tag.encode("ascii")]))
        order = rng.permutation(np.flatnonzero(owner==fold))
        k = len(order)//2
        yield order[:k],order[k:]
        if k:
            yield order[k:],order[:k]


def information_nats(x):
    """Total empirical reverse KL multiplied by the common number of blocks.

    Only strictly beneficial totals past the fitting tolerance enter here.
    Zeros have no effect. Cross-checked against the slower compensated solver.
    """
    x = np.asarray(x,dtype=float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or not x.sum()<0.:
        raise ValueError("Strictly negative block total required")
    if x.max()<=0.:
        return np.inf
    z = x[x!=0.]/x.max()
    mean = x.sum()/x.max()
    largest = float(np.abs(z).max())

    def slope(t):
        u = t*z
        if t*largest<.5:
            return mean+np.sum(z*(u/(1.-u)))
        return np.sum(z/(1.-u))

    root = brentq(slope,0.,np.nextafter(1.,0.),xtol=1.e-200,rtol=2.e-15,maxiter=300)
    v = root*z
    gap = abs(slope(root))/np.abs(z/(1.-v)).sum()
    out = float(centered_log(v).sum())
    if gap>1.e-8 or not 0.<out<np.inf:
        raise ArithmeticError("Invalid KL optimum")
    return out


def select(cost, refs, gamma):
    """Use only arrays for the selection half, all in summed absolute losses.

    Shapes (blocks, actions or references, 2). Index zero is fallback to TREE.
    """
    if (cost.shape!=(len(cost),len(GRID),2) or refs.shape!=(len(cost),len(BASELINES),2)
            or not len(cost) or not np.isfinite(cost).all() or not np.isfinite(refs).all()
            or np.any(cost<0.) or np.any(refs<0.) or not np.array_equal(cost[:,0],refs[:,0])):
        raise ValueError("Bad losses or incorrect fallback")
    total = cost.sum(axis=0)
    caps = refs.sum(axis=0)
    if np.any(caps<=0.):
        return np.zeros(len(CRITERIA),dtype=int)
    adjustment = np.array([1.,1.-gamma])
    candidates = []
    for i in range(1,len(GRID)):
        # Eligibility, signal and information use the same paired differences.
        raw = cost[:,i,None,:]-adjustment*refs
        gain = -raw.sum(axis=0)
        if np.any(gain<=1.e-10*caps):
            continue
        relative = np.min(gain/caps)
        student = np.min(gain/np.sqrt(np.square(raw).sum(axis=0)))
        info = min(information_nats(raw[:,r,j]) for r in range(len(BASELINES)) for j in (0,1))
        scores = (0.,relative,student,info)
        candidates.append((i,scores))
    if not candidates:
        return np.zeros(len(CRITERIA),dtype=int)
    def best(k):
        return min(candidates,key=lambda row:(-row[1][k],total[row[0],1],total[row[0],0],row[0]))[0]
    return np.array([best(j) for j in range(len(CRITERIA))])


def loss_table(y, high, ix, predictions):
    """Aggregate record losses once. Each column is a frozen action."""
    n = int(ix.max())+1
    rare = ix[high]
    def group_cost(x):
        loss = np.abs(x-y)
        return np.stack([np.bincount(ix,weights=loss,minlength=n),
                         np.bincount(rare,weights=loss[high],minlength=n)],axis=1)
    return np.stack([group_cost(x) for x in predictions],axis=1)


def grid_cost(y,high,ix,b,a):
    return loss_table(y,high,ix,(b if t==0. else a if t==1. else b+t*(a-b) for t in GRID))


def score(issued,refs,counts,actions):
    """Evaluate one assembled rule against all three references on the same records."""
    n,h = counts.sum(axis=0)
    if n<=0 or h<=0:
        raise ValueError("Evaluation needs high support")
    delta = issued[:,None,:]-refs
    totals = np.array([[fsum(delta[:,r,j]) for j in (0,1)] for r in range(len(BASELINES))])
    base = refs.sum(axis=0)
    if np.any(base<=0.):
        raise ValueError("A percentage comparison needs a positive benchmark")
    relative = 100.*totals/base
    if len(counts)>1 and counts[:,1].max()<h:
        # Worst remaining sum results from deleting a minimum signed sum.
        def remove(x):
            k = int(x.argmin())
            return fsum(x[:k])+fsum(x[k+1:])
        largest = np.array([[remove(delta[:,r,j]) for j in (0,1)] for r in range(len(BASELINES))])
        stable = bool(np.all(largest[:,0]<=0.) and np.all(largest[:,1]<0.))
    else:
        stable = False
    good = (totals[:,0]<=0.) & (totals[:,1]<0.)
    five = (totals[:,0]<=0.) & (totals[:,1]<=-.05*base[:,1])
    return dict(n=int(n),high=int(h),blocks=len(counts),high_blocks=int((counts[:,1]>0).sum()),
                move_blocks=int((actions>0).sum()),move_records=int(counts[actions>0,0].sum()),
                move_high=int(counts[actions>0,1].sum()),
                mean_step=float(np.sum(GRID[actions]*counts[:,0])/n),
                mae=fsum(issued[:,0])/n,mae_high=fsum(issued[:,1])/h,
                tree_pct=relative[0,0],tree_pct_high=relative[0,1],
                worst_pct=relative[:,0].max(),worst_pct_high=relative[:,1].max(),
                tree=bool(good[0]),joint=bool(good.all()),five=bool(five.all()),
                deletion=bool(good.all() and stable))


def replay(tag,owner,rep,chrono,cost,refs,counts,gamma):
    decisions = np.full((len(CRITERIA),len(owner)),-1,dtype=int)
    high_absent = fallback = calls = 0
    for train,test in partitions(tag,owner,rep,chrono):
        if np.any(decisions[:,test]!=-1) or np.intersect1d(train,test).size:
            raise ValueError("Invalid within-fold split")
        chosen = (select(cost[train],refs[train],gamma) if len(train) else
                  np.zeros(len(CRITERIA),dtype=int))
        if np.any(chosen==0) and not np.all(chosen==0):
            raise ArithmeticError("Controls have different feasible sets")
        decisions[:,test] = chosen[:,None]
        high_absent += int(counts[train,1].sum()==0)
        fallback += int(chosen[0]==0)
        calls += 1
    used = np.flatnonzero(decisions[0]>=0)
    if ((not chrono and len(used)!=len(owner))
            or (chrono and not np.array_equal(used,np.arange(len(owner)//2,len(owner))))
            or np.any(decisions[:,used]<0)):
        raise ArithmeticError("Wrong evaluated blocks")
    rows = []
    for method,action in zip(CRITERIA,decisions[:,used]):
        rows.append(dict(method=method,gamma=gamma,calls=calls,no_high=high_absent,
                         fallback=fallback,**score(cost[used,action],refs[used],counts[used],action)))
    return used,rows


def run():
    source.dv.check_seals()
    keys = ["stage","task","seconds","method"]
    reference = {k:pd.read_csv(DEST/(k+".csv"),float_precision="round_trip").set_index(keys)
                 for k in ("segments","five_percent_step")}
    rows = []
    for stage,tasks in source.TASKS.items():
        chrono = stage=="time"
        for task in tasks:
            for seconds,y,g,t,points,_ in source.load(stage,task):
                high = y>=t
                if seconds:
                    with np.load(Path(".cache")/task/"meta.npz",allow_pickle=False) as f:
                        folds = f["fold"]
                    if set(folds)!={0,1,2,3,4}:
                        raise ValueError("Expected five original folds")
                else:
                    folds = np.zeros(len(y),dtype=int)
                    if chrono and (np.diff(g)<0).any():
                        raise ValueError("Chronological blocks out of order")
                ix,owner = block_index(g,folds)
                counts = np.stack((np.bincount(ix),np.bincount(ix[high],minlength=len(owner))),axis=1)
                refs = loss_table(y,high,ix,(points[r] for r in BASELINES))
                for proposal in DIRECTIONS:
                    cost = grid_cost(y,high,ix,points[TREE],points[proposal])
                    title = dict(stage=stage,task=task,seconds=seconds,proposal=proposal)
                    for rep in range(1 if chrono else REPEATS):
                        for gamma in GAMMAS:
                            used,profile=replay(task,owner,rep,chrono,cost,refs,counts,gamma)
                            rows.extend(dict(title,rep=rep,**v) for v in profile)
                    for j,name in ((3,"static05"),(len(GRID)-1,"full")):
                        choice = np.full(len(used),j,dtype=int)
                        z = score(cost[used,j],refs[used],counts[used],choice)
                        rows.append(dict(title,rep=0,method=name,gamma=None,calls=0,
                                         no_high=0,fallback=0,**z))
                        if proposal in ("P248","P274"):
                            k = (stage,task,seconds,proposal)
                            raw = cost[:,j]-refs[:,0]
                            direct = raw.sum(axis=0)/counts.sum(axis=0)
                            old = reference["segments" if name=="full" else "five_percent_step"].loc[k]
                            np.testing.assert_allclose(direct,[old.delta,old.delta_high],
                                                       atol=5.e-10,rtol=2.e-10)
                        # Direct record-level scores also check the time-only subset.
                        keep = np.isin(ix,used)
                        a,b = points[proposal],points[TREE]
                        pred = a if name=="full" else b+.05*(a-b)
                        errs = abs(y-pred)
                        np.testing.assert_allclose([z["mae"],z["mae_high"]],
                            [errs[keep].mean(),errs[keep&high].mean()],atol=2.e-10,rtol=2.e-11)
                print(stage,task,seconds,"done",flush=True)
    table = pd.DataFrame(rows)
    expected = len(DIRECTIONS)*(25*(REPEATS*len(CRITERIA)*len(GAMMAS)+2)
                                +4*(len(CRITERIA)*len(GAMMAS)+2))
    if (len(rows)!=expected
            or table.duplicated(["stage","task","seconds","proposal","rep","method","gamma"]).any()):
        raise ArithmeticError("Unexpected row count")
    table.to_csv(DEST/"transfer.csv",index=False,float_format="%.17g")
    print("Rows",len(table))


if __name__ == "__main__":
    run()
