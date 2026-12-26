"""Price protected high-label changes on the old marginal empirical laws."""
from __future__ import annotations

from fractions import Fraction
from math import fsum
import numpy as np
import pandas as pd

from experiments import decision_diagnostics as source
from experiments.direction_floor import Market, loss, Credit, _q
from experiments.direction_segments import BASELINES, DEST, TREE


PROPOSALS = ("P274","P248","P274_crps","P268","mix","pool")


def prices(m,extra,rho,unit):
    constant = m.floor(m.base,extra)
    perfect = m.floor(m.mean,extra)
    if not np.isfinite(rho) or _q(rho)>1:
        goal,optimistic = None,None
    else:
        goal = m.needed(rho,extra)
        optimistic = m.needed(rho,extra,True)
        if ((goal is None)!=(optimistic is None)
                or (goal is not None and goal<optimistic-1.e-11)):
            raise ArithmeticError("Favorable oracle must not cost more")
        for good,needed in ((False,goal),(True,optimistic)):
            if needed is None:
                continue
            z = m.level(needed,good)
            error = m.cost(rho,z,good)+extra
            if error>1.e-10 or (needed>m.base+1.e-10 and abs(error)>1.e-10):
                raise ArithmeticError("Unresolved critical expected loss")
    return dict(constant_ceiling=constant,perfect_ceiling=perfect,target_floor=rho,
                credit_pct=None if goal is None else goal*unit,
                oracle_pct=None if optimistic is None else optimistic*unit,
                no_credit_needed=m.allows(m.base,rho,extra),
                possible=goal is not None)


def paired_saving(y,b,shift):
    """Sum pre-minus-post losses using the movement directly on either side."""
    gap=y-b
    return fsum(np.where(gap<=0.,-shift,
                         np.where(gap>=shift,shift,gap-(shift-gap))))


def exact_sum(x):
    """Accumulate dyadic inputs without rounding their total to binary64.

    Split each signed significand into parts no larger than 2**27.
    In a block of at most 2**22 entries every bin of either sum stays
    within the exact integer range of np.bincount's binary64 arithmetic.
    """
    total=Fraction()
    x=np.asarray(x,dtype=np.float64).reshape(-1)
    for i in range(0,len(x),1<<22):
        part=x[i:i+(1<<22)]
        if not np.isfinite(part).all():
            raise ValueError("Finite summands required")
        m,e=np.frexp(part)
        m=np.ldexp(m,53).astype(np.int64)
        low=int(e.min())
        idx=e-low
        h=np.bincount(idx,weights=m>>26)
        l=np.bincount(idx,weights=m&((1<<26)-1))
        value=sum(((int(u)<<26)+int(v))<<j for j,(u,v) in enumerate(zip(h,l)))
        total+=Fraction(value<<max(0,low-53),1<<max(0,53-low))
    return Credit(total)


def improvement(y,b,a):
    """Paired saving of a over b, including tiny terms before reduction."""
    # Expand both absolute values into signed terms, summing before rounding.
    sb=np.sign(y-b)
    sa=np.sign(y-a)
    return exact_sum(np.concatenate(((sb-sa)*y,-sb*b,sa*a)))


def reference_gaps(y,b,high,points):
    return [(improvement(y,b,points[k]),improvement(y[high],b[high],points[k][high]))
            for k in BASELINES]


def high_budget(y,b,high,active,cut):
    pre=b[high]
    post=np.where(active[high],cut,pre)
    return improvement(y[high],pre,y[high]),improvement(y[high],pre,post)


def requirements(gaps,base_high,scale,benefit):
    drop=max(_q(r[0]) for r in gaps)
    high_drop=max(_q(r[1]) for r in gaps)
    target=Credit((_q(base_high)+19*high_drop)/(20*_q(benefit))) if benefit>0. else np.inf
    return Credit(drop/_q(scale)),target


def projected_credit(saved,scale):
    return Credit(_q(saved)/_q(scale))


def projection(a,b,cut,active):
    return np.where(active,np.clip(a,b,cut),b)


def summaries(m,b,y,d,high,active,a,scale,unit,base_high,ref,extra,target=None,cut=None):
    # Assess the original point forecasts only after projection to [b,b+d].
    action=projection(a,b,b+d if cut is None else cut,active)
    clipped=action-b
    saved=improvement(y,b,action)
    v=clipped[active]/d[active]
    z=np.clip((y[active]-b[active])/d[active],0.,1.)
    saving=projected_credit(saved,scale)
    against=fsum(d[active]*loss(v,z))/scale
    if abs(saving+against)>1.e-10:
        raise ArithmeticError("Unnormalized MAE change disagrees")
    t=m.floor(saving,extra)
    info = dict(reference=ref,achieved_pct=saving*unit,
                high_gain_pct=100.*fsum(clipped[high])/base_high,
                floor=t,price_check=None,enough=None if target is None else m.allows(saving,target,extra))
    if t is None:
        return info
    convert=m.converter(t,saving)
    q=convert.apply(v)
    upper=m.cost(t,m.level(saving))+extra
    direct=fsum(d[active]*loss(q,z))/scale+extra
    if np.min(q)<t-1.e-12 or np.max(q)>1.+1.e-12 or direct>upper+1.e-10 or upper>1.e-10:
        raise ArithmeticError("Conversion bound fails direct archived calculation")
    # Save only positive numerical residuals, not a selected forecast.
    return dict(info,price_check=max(0.,direct-upper,upper))


def cell(stage,task,sec,y,cut,p):
    identity=dict(stage=stage,task=task,seconds=sec)
    b=p[TREE]
    high=y>=cut
    d=np.maximum(cut-b,0.)
    use=d>0.
    if not high.any() or not use.any():
        raise ValueError("Need a high stratum and positive available movement")
    residual=np.clip((y[use]-b[use])/d[use],0.,1.)
    market=Market(residual,d[use],original=(y[use],b[use],cut))
    total=market.scale
    budgets=reference_gaps(y,b,high,p)
    high_tree,htotal=high_budget(y,b,high,use,cut)
    all_tree=improvement(y,b,y)
    if not all_tree>0. or not high_tree>0.:
        raise ArithmeticError("Expected positive ordinary and high baselines")
    unit=100.*total/all_tree
    stats,checks=[],[]
    for name,include in (("tree",budgets[:1]),("joint",budgets)):
        extra,rho=requirements(include,high_tree,total,htotal)
        price=prices(market,extra,rho,unit)
        for field in ("constant_ceiling","perfect_ceiling"):
            t=price[field]
            if t is None:
                continue
            delta=t*d
            if field=="perfect_ceiling":
                delta=np.clip(y-b,delta,d)
            observed=extra-paired_saving(y,b,delta)/total
            if observed>1.e-10 or (t<1.-1.e-10 and abs(observed)>1.e-10):
                raise ArithmeticError("Ceiling disagrees with direct MAE")
        stats.append(dict(identity,reference=name,baseline=all_tree/len(y),baseline_high=high_tree/high.sum(),
                          ordinary_gap_pct=extra*unit,base_gain_pct=market.base*unit,
                          perfect_gain_pct=market.mean*unit,under_high=int((use&high).sum()),
                          high_count=int(high.sum()),gap_ratio=htotal/high_tree,
                          price_at_target_pct=market.price(rho)*unit if np.isfinite(rho) and _q(rho)<=1 else None,
                          **price))
        for proposal in PROPOSALS:
            row=summaries(market,b,y,d,high,use,p[proposal],total,unit,high_tree,name,extra,rho,cut)
            floor=row["floor"]
            checks.append(dict(identity,proposal=proposal,**row,
                               assured_pct=None if floor is None else 100.*floor*htotal/high_tree))
    return stats,checks


def run():
    source.dv.check_seals()
    prices_all,checks_all=[],[]
    for stage,tasks in source.TASKS.items():
        for task in tasks:
            for sec,y,_,cut,p,_ in source.load(stage,task):
                prices_cell,checks_cell=cell(stage,task,sec,y,cut,p)
                prices_all.extend(prices_cell)
                checks_all.extend(checks_cell)
            print(stage,task,"done",flush=True)
    DEST.mkdir(parents=True,exist_ok=True)
    price,check=pd.DataFrame(prices_all),pd.DataFrame(checks_all)
    keys=["stage","task","seconds","reference"]
    if (len(price)!=58 or len(check)!=348 or price.duplicated(keys).any()
            or check.duplicated(keys+["proposal"]).any()):
        raise ArithmeticError("Incorrect floor panel counts")
    price.to_csv(DEST/"floor_prices.csv",index=False,float_format="%.17g")
    check.to_csv(DEST/"floor_credits.csv",index=False,float_format="%.17g")
    print(price.groupby(["stage","reference"])[["possible","no_credit_needed"]].sum())
    print("Maximum numerical residual after projection",check.price_check.max())


if __name__=="__main__":
    run()
