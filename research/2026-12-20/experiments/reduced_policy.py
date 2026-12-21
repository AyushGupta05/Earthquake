"""P146. ABE and risk comparisons using only ABE at training and inference."""
from __future__ import annotations

import gzip
import json

import numpy as np

from experiments.compact import write
from experiments.exchange_audit import fitted
from experiments.exchange_policy import CHECKS, MAIN
from experiments.matched_rule import fit, inputs, Rule
from experiments.paired_seeds import layout
from experiments.replay import DURATIONS, median
from experiments.replay_identity import file_id
from experiments.triplet import ORDERS


ACTIONS = ("","_pool","_mean","_anchor","_tilt","_half")
REDUCED = tuple(k+"_3" for k in (*MAIN,*CHECKS))


def members(bank,order):
    return {k:bank[v] for k,v in layout(order).items()}


def single(source,duration,rule,block,signals,idx):
    site,station,spec,pulse = signals
    j = DURATIONS.index(duration)
    mass = {k:x[block,j] for k,x in source.items()}
    p,r,_ = inputs("ABE",mass)
    z = rule.epochs[duration].estimate(p,r,station[idx],spec[idx,j],pulse[idx,j],site[idx],
                                       rule.g,True)
    return (z["P58"],median(p),np.mean([median(mass[k]) for k in "ABE"],axis=0,dtype=float),
            z["P58_anchor"],z["P58_tilt"],z["P58_half"])


def solve(tag,role,source,observations,signals,order,folder,fast=True):
    y,seq,events = observations
    site,station,spec,wave = signals
    ix,te,k = role.panel,role.test,role.testfold
    n = len(ix)
    if (order not in ORDERS or set(source)!=set("ABE") or
            any(np.shape(a)!=(n,) for a in observations) or not len(te) or
            np.intersect1d(ix,te).size or any(v.shape!=(n+len(te),3,101)
                                             for v in source.values())):
        raise ValueError("Require the three inputs and distinct calibration and holdout rows")
    file = folder/(order+".json.gz")
    folder.mkdir(exist_ok=True,parents=True)
    panel = {a:v[:n] for a,v in source.items()}
    write(file,fit(tag,k,"ABE",panel,y,role.weights,seq,events,site[ix],
                   station[ix],spec[ix],wave[ix]))
    with gzip.open(file,"rt") as f:
        rule = Rule(json.load(f),tag,k,"ABE",fast)
    key = "S"+order
    forecasts = {key+suffix:np.full((len(te),3),np.nan) for suffix in ACTIONS}
    checks = []
    for j,d in enumerate(DURATIONS):
        for start in range(0,len(te),8192):
            part = slice(start,start+8192)
            block = slice(n+start,n+start+8192)
            args = source,d,rule
            out = single(*args,block,signals,te[part])
            one = single(*args,slice(n+start,n+start+1),signals,te[start:start+1])
            for name,x,x0 in zip(forecasts,out,one,strict=True):
                forecasts[name][part,j] = x
                checks.append(abs(x[0]-x0[0]))
    if not np.isfinite(checks).all() or max(checks)>1.e-6:
        raise ArithmeticError("Batched and singleton readouts disagree")
    return forecasts,dict(order=order,fold=k,g=rule.g,policy=file_id(file),
                          max_singleton=max(checks),calibration=n,held=len(te))


def split_panel(source,n):
    if set(source)!=set("ABE") or n<1 or n>=len(source["A"]):
        raise ValueError("Expected ABE and both roles")
    def apply(sl):
        # No fourth ensemble member, even as an internal comparator.
        m = len(source["A"][sl])
        p = np.empty((m,3,101),dtype=np.float32)
        r,e = np.empty((2,m,3),dtype=np.float32)
        for start in range(0,m,8192):
            z = slice(start,start+8192)
            for j in range(3):
                block = {k:v[sl][z,j] for k,v in source.items()}
                p[z,j],r[z,j],e[z,j] = inputs("ABE",block)
        return p,r,e
    return apply(slice(n)),apply(slice(n,None))


def compare_rules(tag,role,source,observations,signals):
    panel,test = split_panel(source,len(role.panel))
    y,seq,_ = observations
    log = []
    result = {k:np.empty((len(role.test),3)) for k in REDUCED}
    for j in range(3):
        out,items = fitted(tag,role,panel,test,signals[1:],y,seq,j)
        for key,x in out.items():
            result[key+"_3"][:,j] = x
        log.extend(dict(item,method=item["method"]+"_3") for item in items)
    return result,log


def run_role(tag,role,bank,labels,signals,folder,previous=None,fast=True):
    out,policies = {},[]
    for order in ORDERS:
        estimates,record = solve(tag,role,members(bank,order),labels,signals,order,folder,fast)
        out.update(estimates)
        policies.append(record)
        if previous is not None:
            for suffix in ("","_pool","_mean"):
                name = "S"+order+suffix
                np.testing.assert_array_equal(out[name],previous[name])
    for order in ORDERS:
        swap = order[1]+order[0]+order[2]
        for suffix in ("_pool","_mean"):
            np.testing.assert_array_equal(out["S"+order+suffix],out["S"+swap+suffix])
    other,settings = compare_rules(tag,role,members(bank,"012"),labels,signals)
    out.update(other)
    if not all(np.isfinite(v).all() and v.shape==(len(role.test),3) for v in out.values()):
        raise ArithmeticError("Invalid forecasts")
    return out,policies,settings
