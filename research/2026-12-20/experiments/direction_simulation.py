"""Prespecified retrospective-method stress test on populations with exact risks."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import chain
from math import sqrt

import numpy as np
import pandas as pd
from scipy.special import betaincinv, logsumexp

from experiments.direction_closure import close_interval, close_unstructured, fill_interval
from experiments.direction_segments import DEST


GRID = np.arange(1,100)/100.
BETS = np.array([.02,.05,.1,.2,.4,.65,.85,.95])
LEVEL = .05
ROOT_SEED = 261226
REPS = 20000
BATCH = 250
SIZES = (400,2000,8000)
CANDIDATE = "interval_witness"
STANDARD = ("bonferroni","arithmetic_closure","center_out","two_branches",
            "split_order","split_one","ordered_by_risk")


@dataclass(frozen=True)
class Environment:
    lower: float
    upper: float
    middle: float | None = None
    prevalence: float = .02

    @cached_property
    def atoms(self):
        p = self.prevalence
        c = self.middle
        labels = np.array([0.,1.]) if c is None else np.array([0.,c,1.])
        probs = np.array([1.-p,p]) if c is None else np.array([.16,.84-p,p])
        loss = np.sum(probs*np.abs(self.upper-labels))
        tail_err = 1.-self.lower
        low_err = (loss-p*tail_err)/(1.-p)
        if not (np.all(probs>0.) and 0. < tail_err < 1. and 0. < low_err < 1.):
            raise ValueError("Inadmissible generator parameters")
        err = np.where(labels==1.,tail_err,low_err)
        wrong = np.where(labels==1.,0.,labels+1.)
        y, r = np.tile(labels,2), np.r_[labels,wrong]
        chance = np.r_[probs*(1.-err),probs*err]
        np.testing.assert_allclose(chance.sum(),1.,atol=1.e-14,rtol=0.)
        return y, r, chance, err

    @cached_property
    def changes(self):
        y, r, _, _ = self.atoms
        diff = np.abs(y[:,None]-GRID)-np.abs(y-r)[:,None]
        return np.stack((diff,diff*(y[:,None]==1.)),axis=1)

    @cached_property
    def truth(self):
        means = np.einsum("i,ijk->jk",self.atoms[2],self.changes)
        # Exact design probabilities are small decimal fractions. Only analytic
        # equalities are within 1e-12 of zero, independently checked in tests.
        return means < -1.e-12

    @cached_property
    def coefficients(self):
        upper = np.stack((np.maximum(GRID,1.-GRID),1.-GRID))
        scaled = self.changes/upper
        if scaled.max()>1.+1.e-12:
            raise ArithmeticError("Upper bound too small")
        factors = np.log1p(-scaled[...,None]*BETS)
        return factors.reshape(len(factors),-1)

    def log_e(self, count):
        grouped = np.einsum("ai,ij->aj",count.astype(float),self.coefficients)
        if not np.isfinite(grouped).all():
            raise ArithmeticError("Nonfinite log bet")
        log_bets = grouped.reshape(len(count),2,len(GRID),len(BETS))
        return logsumexp(log_bets,axis=-1)-np.log(len(BETS))

    def oracle(self, count, budget):
        # This control knows the true label probabilities and the error model.
        y, _, w, _ = self.atoms
        h = len(y)//2
        total = count.sum(axis=1)
        high = count[:,h-1]+count[:,-1]
        high_lcb = lower_limit(count[:,-1],high,budget)
        low_lcb = lower_limit(count[:,h:-1].sum(axis=1),total-high,budget)
        expected = np.einsum("i,ij->j",w,np.abs(y[:,None]-GRID))
        ref = self.prevalence*high_lcb+(1.-self.prevalence)*low_lcb
        return (expected<ref[:,None]-1.e-12) & (1.-GRID<high_lcb[:,None]-1.e-12)


def lower_limit(k, n, alpha):
    # One-sided exact lower bound. Zero successes includes the empty stratum.
    return np.where(k>0,betaincinv(np.maximum(k,1),n-k+1,alpha),0.)


WORLDS = {
    "gap":(Environment(.60,.55),),
    "touch":(Environment(.60,.60),),
    "central":(Environment(.40,.65),),
    "right":(Environment(.68,.90),),
    "left":(Environment(.08,.31),),
    "thin":(Environment(.55,.63),),
    "rare":(Environment(.40,.65,prevalence=.002),),
    "interior":(Environment(.57,.83,.72),),
    "four":(Environment(.50,.86,.67),Environment(.53,.82,.72),
            Environment(.57,.91,.79),Environment(.45,.78,.62)),
    "conflict":(Environment(.70,.90,.78),Environment(.35,.64,.55)),
}


def sequence(accepted, order):
    """Test in a fixed or independent-pilot order, stopping at the first failure."""
    order = np.broadcast_to(order,accepted.shape)
    passed = np.logical_and.accumulate(np.take_along_axis(accepted,order,axis=1),axis=1)
    answer = np.zeros_like(accepted)
    np.put_along_axis(answer,order,passed,axis=1)
    return answer


def cap(log_values):
    return np.exp(np.minimum(log_values,np.log((len(GRID)+2)/LEVEL)))


def methods(e, first_log, held, oracle, binary):
    """Evidence has shape (trial, requirement, action)."""
    z = e.min(axis=1)
    m = len(GRID)
    mid = m//2
    d = np.arange(m)
    center = np.argsort(abs(d-mid),kind="stable")
    results = {
        CANDIDATE:close_interval(e,LEVEL),
        "interval_min_first":close_interval(z[:,None,:],LEVEL),
        "arithmetic_closure":close_unstructured(e,LEVEL),
        "bonferroni":z>=m/LEVEL,
        "unadjusted":z>=1./LEVEL,
        "center_out":sequence(z>=1./LEVEL,center),
        "known_proportions":oracle,
    }
    branches = z>=2./LEVEL
    out = np.empty_like(branches)
    out[:,mid:] = np.logical_and.accumulate(branches[:,mid:],axis=1)
    out[:,:mid+1] = np.logical_and.accumulate(branches[:,mid::-1],axis=1)[:,::-1]
    results["two_branches"] = out
    order = np.argsort(-first_log.min(axis=1),axis=1,kind="stable")
    passed = held.min(axis=1)>=1./LEVEL
    results["split_order"] = sequence(passed,order)
    results["split_one"] = (order[:,:1]==d)&passed
    if binary:
        overall = e[:,::2,:].min(axis=1)>=2./LEVEL
        high = e[:,1::2,:].min(axis=1)>=2./LEVEL
        results["ordered_by_risk"] = (np.logical_and.accumulate(overall,axis=1) &
                                      np.logical_and.accumulate(high[:,::-1],axis=1)[:,::-1])
    results = {k:fill_interval(v) for k,v in results.items()}
    for k in ("arithmetic_closure","interval_min_first","bonferroni"):
        if (results[k]&~results[CANDIDATE]).any():
            raise AssertionError("Unexpected loss of inclusion against "+k)
    return results


def experiments(worlds, n, repeats, rng):
    """Split draws have disjoint independent counts and the correct sum law."""
    pilots, held, complete, known = [],[],[],[]
    m = int(n*.3)
    for w in worlds:
        probabilities = w.atoms[2]
        a = rng.multinomial(m,probabilities,size=repeats)
        b = rng.multinomial(n-m,probabilities,size=repeats)
        pilots.append(w.log_e(a))
        held.append(w.log_e(b))
        complete.append(w.log_e(a+b))
        known.append(w.oracle(a+b,LEVEL/(2.*len(worlds))))
    return methods(cap(np.concatenate(complete,axis=1)),np.concatenate(pilots,axis=1),
                   cap(np.concatenate(held,axis=1)),np.logical_and.reduce(known),
                   all(w.middle is None for w in worlds))


def duplicate(rng, repeats):
    w = WORLDS["touch"][0]
    count = rng.multinomial(200,w.atoms[2],size=repeats)
    return {key:close_interval(cap(w.log_e(count*factor)),LEVEL)
            for key,factor in (("independent_units",1),("false_independence",10))}

def tally(actions, truth):
    stats = {}
    recovered = {}
    for key,mask in actions.items():
        valid = (mask & truth).sum(axis=1)
        wrong = (mask & ~truth).any(axis=1)
        hits = valid>0
        stats[key] = dict(false_count=int(wrong.sum()),hit_count=int(hits.sum()),
                          abstain_count=int((~mask.any(axis=1)).sum()),
                          safe_hit_count=int((hits&~wrong).sum()),recovered=int(valid.sum()),
                          recovered_sq=int(np.square(valid).sum()))
        recovered[key] = hits
    if CANDIDATE in actions:
        for key,x in recovered.items():
            stats[key]["candidate_only"] = int((~x & recovered[CANDIDATE]).sum())
            stats[key]["control_only"] = int((x & ~recovered[CANDIDATE]).sum())
    return stats


def run_cell(name,n,repeat=REPS):
    duplicate_test = name=="duplicate"
    worlds = WORLDS["touch" if duplicate_test else name]
    truth = np.concatenate([w.truth for w in worlds]).all(axis=0)
    # Named seeds keep the stream invariant to processing order.
    rng = np.random.default_rng(np.random.SeedSequence([ROOT_SEED,n,*name.encode("ascii")]))
    totals = {}
    for start in range(0,repeat,BATCH):
        size = min(BATCH,repeat-start)
        actions = duplicate(rng,size) if duplicate_test else experiments(worlds,n,size,rng)
        for key,stat in tally(actions,truth).items():
            bucket=totals.setdefault(key,{})
            for k,v in stat.items():
                bucket[k]=bucket.get(k,0)+v
    g=int(truth.sum())
    rows=[]
    for method,stats in totals.items():
        row=dict(world=name,nominal_units=n,
                 independent_units=200 if duplicate_test else n,
                 environments=len(worlds),method=method,reps=repeat,good_points=g,
                 **stats,
                 false_rate=stats["false_count"]/repeat,hit=stats["hit_count"]/repeat,
                 safe_hit=stats["safe_hit_count"]/repeat,abstain=stats["abstain_count"]/repeat,
                 recall=stats["recovered"]/(g*repeat) if g else None)
        row["recall_se"] = (sqrt(max(0.,stats["recovered_sq"]/(repeat*g*g)-row["recall"]**2)
                                 /(repeat-1)) if g else None)
        if not duplicate_test:
            a,b=stats["candidate_only"],stats["control_only"]
            diff=(a-b)/repeat
            row.update(advantage=diff,paired_se=sqrt(max(0.,(a+b)/repeat-diff**2)/(repeat-1)))
        rows.append(row)
    return rows


def run():
    rows=[]
    for name,n in chain(((w,n) for w in WORLDS for n in SIZES),[("duplicate",2000)]):
        results=run_cell(name,n)
        rows.extend(results)
        print(name,n,results[0]["good_points"],results[0]["hit"],results[0]["false_rate"],flush=True)
    df=pd.DataFrame(rows)
    if df.duplicated(["world","nominal_units","method"]).any():
        raise ArithmeticError("Duplicate simulation outputs")
    DEST.mkdir(parents=True,exist_ok=True)
    df.to_csv(DEST/"simulation.csv",index=False,float_format="%.17g")
    print("Rows",len(rows),"world-size pairs",len(df.groupby(["world","nominal_units"])))


if __name__ == "__main__":
    run()
