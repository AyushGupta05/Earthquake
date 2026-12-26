"""Order-preserving miscalibration of the separate risk score and transfer of prefix bills.

Never changes the forecasts reported in the primary experiment. All new decisions
are fitted on the outer training panel. Summaries of test inputs are diagnostics.
"""
import argparse
from dataclasses import dataclass,replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.confirm import SPEND
from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.quantile_audit import center,SOURCES
from experiments.quantile_budget import group,Policy,solve
from experiments.quantile_rule import calibration,calibrated_rule,calibrated_fraction
from experiments.replay import DURATIONS,median
from experiments.screen import read

# Only transform the separate score used by the spending rule.
POWERS=(.125,.25,.5,1.,2.,4.,8.)


def warp(c,power):
    if not np.isfinite(power) or not power>0:
        raise ValueError("Expected strictly positive exponent")
    s=c.score**power
    if np.any((c.score>0.)&(s==0.)):
        raise ArithmeticError("Lost score information")
    return replace(c,score=s)


def competitor(c,w):
    return {key:calibrated_rule(warp(c,key),w) for key in POWERS}


def allocations(ev,rule,competitors):
    values={"rank":rule.movement(ev.score,ev.free,ev.sizes)}
    for exponent,model in competitors.items():
        moved=calibrated_fraction(warp(ev,exponent),model)
        values[str(exponent)]=ev.free+np.sum(ev.sizes*moved,axis=1)
    return values


@dataclass
class Profile:
    keys: np.ndarray
    # Free quantity and positive capacities accumulated over score prefixes.
    stock: np.ndarray
    prices: np.ndarray
    credit: float
    oracle: np.ndarray

    def ratio(self,movement):
        return float(np.divide(movement,self.oracle,out=np.ones_like(self.oracle),where=self.oracle>0).min())


def profile(score,free,sizes,prices,w,credit,movement):
    """All prefix oracles, using a streaming cost scan rather than a per-prefix LP."""
    w=np.asarray(w,float)
    w=w/w.sum()
    cash=float(np.sum(w*credit))*SPEND
    keys,base,caps=group(score,free,sizes,w)
    stock=np.column_stack([base,caps])
    np.cumsum(stock,axis=0,out=stock)
    left=np.full(len(keys),cash)
    oracle=stock[:,0].copy()
    for k,price in enumerate(prices):
        take=np.minimum(stock[:,k+1],left/price)
        oracle+=take
        left=np.maximum(0.,left-price*take)
    index=np.searchsorted(-keys,-score)
    actual={k:np.bincount(index,weights=w*v,minlength=len(keys)).cumsum()
            for k,v in movement.items()}
    return Profile(keys,stock,prices,cash/SPEND,oracle),actual


def discrepancy(mu,nu):
    """Compare prefix masses on the union of score support including ties."""
    if not np.array_equal(mu.prices,nu.prices):
        raise ValueError("Different prices")
    points=-np.union1d(mu.keys,nu.keys)[::-1]
    def which(v):
        return np.searchsorted(-v.keys,points,side="right")-1
    a,b=which(mu),which(nu)
    eps=np.zeros(len(mu.prices)+1)
    for lo in range(0,len(points),8192):
        i=slice(lo,lo+8192)
        x=np.where((a[i]<0)[:,None],0.,mu.stock[a[i]])
        y=np.where((b[i]<0)[:,None],0.,nu.stock[b[i]])
        eps=np.maximum(eps,np.abs(x-y).max(0))
    cost=abs(mu.credit-nu.credit)+np.sum(eps[1:]*mu.prices)
    oracle=eps.sum()+SPEND*abs(mu.credit-nu.credit)/mu.prices[0]
    return dict(max_movement_discrepancy=float(eps.sum()),max_cost_discrepancy=float(cost),
                max_oracle_discrepancy=float(oracle))


def study_calibration(c,w,rank,controls):
    w=w/w.sum()
    actions=allocations(c,rank,controls)
    mu,acc=profile(c.score,c.free,c.sizes,c.prices,w,c.credit,actions)
    costs={k:float(np.sum(w*c.expense(d))) for k,d in actions.items()}
    if not np.isfinite(list(costs.values())).all() or max(costs.values())>-(1.-SPEND)*mu.credit+1.e-10:
        raise ValueError("A comparator exceeded the fitted budget")
    return mu,acc,costs


def trial(tag,source,root,dest,extra=False):
    src=tag.split("_")[0]
    suffix=tag+"_"+source
    t=CUTOFF[tag]
    folder=root/tag
    ordered=root/(src+"_ordered")
    y,fold,ev,seq=metadata(root/src,src,full=src!="ceed")
    heads=read(folder)
    r=median(heads["mix"]).astype(float)
    static=np.load(ordered/"full_static.npy",mmap_mode="r") if source!="pool" else None
    records=json.loads((dest/f"quantile_fit_{suffix}.json").read_text())
    rows,stability=[],[]
    settings={(a["fold"],a["seconds"]):a for a in records}
    for j,d in enumerate(DURATIONS):
        pred,ledger={},{}
        for k in range(5):
            test=np.flatnonzero(fold==k)
            setting=settings[k,d]
            rank=Policy(np.array(setting["thresholds"]),np.array(setting["ties"]))
            with np.load(folder/"pricing"/f"panel{k}.npz") as panel:
                ix,w,pmf,ref=panel["ix"],panel["weight"],panel["p"][:,j],panel["r"][:,j]
            if (fold[ix]==k).any():
                raise ValueError("Incorrect panel")
            arm=None
            if static is not None:
                with np.load(ordered/f"full_panel{k}.npz") as z:
                    if not np.array_equal(ix,z["ix"]) or not np.array_equal(w,z["weight"]):
                        raise ValueError("Panel alignment")
                    arm=z["p"][:,j]
            c=calibration(center(pmf,arm,source),ref,t)
            controls=competitor(c,w)
            mu,totals,training_cost=study_calibration(c,w,rank,controls)
            rank_value=mu.ratio(totals["rank"])
            if abs(rank_value-setting["order"])>2.e-7:
                raise ArithmeticError("Reported fraction differs from threshold policy")
            if extra:
                q,base,caps=group(c.score,c.free,c.sizes,w/w.sum())
                for reserve in (0.,.25,.5,.75,1.):
                    p=solve(base,caps,c.prices,setting["budget"],reserve=reserve)
                    stability.append(dict(catalogue=tag,source=source,seconds=d,fold=k,reserve=reserve,
                           ordered=p.level,arbitrary=p.robust,best_arbitrary=p.max_robust,cost=p.cost))
            n=len(test)
            free,score,credit=[np.empty(n) for _ in range(3)]
            sizes=np.empty((n,len(c.prices)))
            for first in range(0,n,8192):
                sl=slice(first,first+8192)
                i=test[sl]
                pool=np.mean([a[i,j] for a in heads.values()],axis=0,dtype=float) if source!="static" else None
                resp=static[i,j] if static is not None else None
                v=calibration(center(pool,resp,source),r[i,j],t)
                free[sl],sizes[sl],score[sl],credit[sl]=v.free,v.sizes,v.score,v.credit
                for key,step in allocations(v,rank,controls).items():
                    if key not in pred:
                        pred[key]=np.full(len(r),np.nan)
                        ledger[key]=np.full(len(r),np.nan)
                    pred[key][i]=np.minimum(v.cap,v.reference+step)
                    ledger[key][i]=v.expense(step)
            moves={key:a[test]-r[test,j] for key,a in pred.items()}
            nu,achieved=profile(score,free,sizes,c.prices,np.ones(n),credit,moves)
            shifts=discrepancy(mu,nu)
            for key,step in totals.items():
                achieved_cost=float(ledger[key][test].mean())
                gain=mu.ratio(step)
                bound=shifts["max_movement_discrepancy"]+gain*shifts["max_oracle_discrepancy"]
                actual_deficit=np.max(gain*nu.oracle-achieved[key])
                if (abs(achieved_cost-training_cost[key])>shifts["max_cost_discrepancy"]+1.e-9 or
                        actual_deficit>bound+1.e-9 or gain>rank_value+1.e-7):
                    raise ArithmeticError("Prefix transfer identity failed")
                rows.append(dict(catalogue=tag,source=source,seconds=d,fold=k,method=key,
                     panel_ratio=gain,test_ratio=nu.ratio(achieved[key]),
                     panel_cost=training_cost[key],test_cost=achieved_cost,
                     within_budget=achieved_cost<=-(1-SPEND)*nu.credit+1.e-10,
                     shift_certifies=training_cost[key]+shifts["max_cost_discrepancy"]<=0.,
                     additive_loss_bound=bound,actual_shortfall=actual_deficit,**shifts))
            del sizes,nu
        with np.load(folder/f"quantile_{source}.npz") as saved:
            np.testing.assert_allclose(pred["rank"],saved["P11"][:,j],rtol=0,atol=1.e-10)
            np.testing.assert_allclose(pred["1.0"],saved["probability"][:,j],rtol=0,atol=1.e-10)
        if j==0:
            results=[]
        for key,a in pred.items():
            if (a<r[:,j]).any() or any(((a>=z)!=(r[:,j]>=z)).any() for z in (3.95,t-.05,t)):
                raise ValueError("Outside hard bounds")
            stats=summarize(y,ev,seq,t,a,r[:,j])
            band=cvar_band(abs(y-a),abs(y-r[:,j]))
            results.append(dict(catalogue=tag,source=source,seconds=d,method=key,**stats,
                                point_pass=stats["d_MAE"]<=0 and stats["d_tail"]<0,**band))
        print(tag,source,"score stress",d,flush=True)
    pd.DataFrame(rows).to_csv(dest/f"prefix_deficits_{suffix}.csv",index=False)
    pd.DataFrame(results).to_csv(dest/f"score_power_{suffix}.csv",index=False)
    if extra:
        pd.DataFrame(stability).to_csv(dest/f"order_reserve_{suffix}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--source",nargs="+",default=["pool"],choices=SOURCES)
    p.add_argument("--extra",action="store_true")
    a=p.parse_args()
    for tag in a.catalogues:
        for source in a.source:
            trial(tag,source,a.root,a.dest,a.extra)
