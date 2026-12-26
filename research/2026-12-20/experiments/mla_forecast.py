"""P143. Forecasts for capped and uncapped MLAAPDE using calibration labels only."""
from __future__ import annotations

from contextlib import contextmanager
import gzip
import json

import numpy as np

from experiments.bag_audit import procedure as grouped
from experiments.compact import keys
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.fresh_score import masses, calibrate, points
from experiments.mla_fit import TAG, T, BUDGET, SPLIT, check
from experiments.projection import UniformBins
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.retained_audit import procedure as retained
from experiments.screen import HEADS
from experiments.spectral import descriptors
from experiments.time_audit import pool
from experiments.trim_audit import predictions as linked
from experiments.trim_vote import apply as combine
from experiments.weak_motion import describe
from experiments.yardstick_audit import fold_fit


@contextmanager
def register():
    if TAG in CUTOFF or TAG in THRESHOLDS:
        raise ValueError("Catalogue name already assigned")
    CUTOFF[TAG] = THRESHOLDS[TAG] = T
    try:
        yield
    finally:
        del CUTOFF[TAG],THRESHOLDS[TAG]


def features(raw,sec,family):
    if raw.shape!=(len(family),3,100*sec) or not np.isin(family,("HH","HN","BH")).all():
        raise ValueError("Expected aligned regional USGS channels and a single deadline")
    x = np.asarray(raw,float)
    return descriptors(x,sec).astype("f4"),describe(x,np.asarray(family)=="HN").astype("f4")


def signals(folder,station,family,static):
    sites = keys(station,family)
    spec, motion = [], []
    for sec in DURATIONS:
        x = np.load(folder/f"prefix{sec}.npy",mmap_mode="r")
        if len(x)!=len(sites):
            raise ValueError("Missing input")
        a,b = zip(*(features(x[i:i+1024],sec,family[i:i+1024]) for i in range(0,len(x),1024)))
        spec.append(np.concatenate(a))
        motion.append(np.concatenate(b))
    return sites,static,np.stack(spec,1),np.stack(motion,1)


def stack(entries):
    if len(entries)!=3 or not all(set(z)==set(entries[0]) for z in entries):
        raise ValueError("Inconsistent deadline coverage")
    return {key:np.column_stack([r[key] for r in entries]) for key in entries[0]}


def protected(folder,uid,role,y,panel,held):
    out, rows = [], []
    for j,d in enumerate(DURATIONS):
        a,h = panel[j],held[j]
        info = dict(catalogue=TAG,fold=role.testfold,seconds=d,source=uid)
        v, logs = retained(folder/f"retained_{d}.json",dict(**info,models=15),T,
                           (a["mix"],a["P58"],y,role.weights),(h["mix"],h["P58"]))
        pred = {"P122":v["P122"],"P122_whole":v["whole"],"P122_half":v["half"]}
        rows.extend(dict(**line,policy="P122") for line in logs)
        for n,key in ((6,"eqdgr"),(15,"P58")):
            train = a["mix"],a[key],a["pool"],panel[-1]["pool"],y,role.weights
            b, logs = grouped(folder/f"grouped_{n}_{d}.json",dict(**info,models=n),T,train,
                              (h["mix"],h[key]))
            for label,x in b.items():
                pred[f"P127_{n}"+("" if label=="P127" else "_"+label)] = x
            rows.extend(dict(**line,policy="P127") for line in logs)
        out.append(pred)
    return stack(out), rows


def issue(cache,uid,role,data,bank,y,seq,event):
    """The three supplied label/group arrays must be restricted to the panel."""
    site,station,spec,u = data
    ix,te = role.panel,role.test
    n = len(ix)
    if (any(z.shape!=(n,) for z in (y,seq,event)) or len(np.intersect1d(ix,te)) or
            any(v.shape!=(n+len(te),3,101) for v in bank.values())):
        raise ValueError("Unaligned decision roles")
    folder = cache/f"fold{role.testfold}"
    draws = {name:bank[name][:n] for name in HEADS}
    cal = (y,role.weights,seq,event,site[ix],station[ix],spec[ix],u[ix])
    model,support,students,info = calibrate(TAG,role,draws,cal,cache)
    def evaluate(start,ids):
        return [points(model,support,students,data,bank,start,ids,0,len(ids),j) for j in range(3)]
    panel = evaluate(0,ix)
    held = evaluate(n,te)
    chosen = (*HEADS,"free15","pool","ordinary","P58","P58_anchor","P58_tilt","P58_half",
              "P58_unwarped","P58_fixed","P58_alarm","P66","P66_site","P66_weight","P66_alarm")
    out = stack([{k:z[k] for k in chosen} for z in held])
    mass = pool(bank,slice(None))
    mix,eq = (median(bank[k]) for k in ("mix","eqdgr"))
    p = np.column_stack([UniformBins(mass[:n,j]).quantile(.5) for j in range(3)])
    evidence = dict(y=y,w=role.weights,sequence=seq,p=p,e=eq[:n])
    with gzip.open(folder/"compact.json.gz","rt") as f:
        compact = json.load(f)
    forecast,trim = linked(TAG,role.testfold,T,compact,support[1.].c,evidence,site[te],
                          out["P58_anchor"],out["P58_tilt"],out)
    for key in ("anchor","tilt","half"):
        np.testing.assert_allclose(forecast.pop(key),out["P58_"+key],atol=1.e-9,rtol=0.)
    out.update(forecast)
    if not (y>=T).any():
        for key in ("P58","P66","P137","P137_site"):
            np.testing.assert_array_equal(out[key],out["P58_anchor"])

    base = mass[:n],mix[:n],eq[:n]
    test = mass[n:],mix[n:],eq[n:]
    challenger, logs = [], []
    for j in range(3):
        a,rows = fold_fit(TAG,role,base,test,(station,spec,u),y,seq,j)
        logs.extend(rows)
        for key in ("mix","pool","eqdgr"):
            np.testing.assert_allclose(a.pop(key),out[key][:,j],atol=1.e-9,rtol=0.)
        challenger.append(a)
    extra,policy = protected(folder,uid,role,y,panel,held)
    if set(out)&(set(challenger[0])|set(extra)) or set(challenger[0])&set(extra):
        raise ValueError("Duplicate decision name")
    out.update(stack(challenger))
    out.update(extra)
    single = replay_single(model,bank,data,role,out,trim)
    return out,dict(decision=info,policy=policy,yardstick=logs,trim=[trim],single=single)


def replay_single(model,bank,data,role,out,trim):
    site,station,spec,u = data
    n,te = len(role.panel),role.test
    logs = []
    for j,d in enumerate(DURATIONS):
        ids = np.linspace(0,len(te)-1,min(64,len(te)),dtype=int)
        errors = []
        for i in ids:
            row = te[i:i+1]
            p = {h:bank[h][n+i:n+i+1,j] for h in HEADS}
            z = model.correct(p,d,station[row],spec[row,j],u[row,j],site[row],True)
            off = np.array([model.epochs[d].moves.get(site[row[0]],0.)])
            for key in ("P58","P66","P137","P137_site"):
                a = combine(z["P58_anchor"],z["P58_tilt"],off,
                            (trim["weight_"+key],trim["site_"+key]))
                errors.append(abs(a[0]-out[key][i,j]))
        if not np.isfinite(errors).all() or max(errors)>1.e-6:
            raise ArithmeticError("Scalar and batched estimators disagree")
        logs.append(dict(seconds=d,rows=len(ids),comparisons=len(errors),max_abs=max(errors)))
    return logs


def predict(root,study,pins,uncapped):
    uid,meta,role = check(root,study,pins)
    cache = root/SPLIT
    data = signals(root/"data",meta["station"],meta["family"],meta["static"])
    bank,fitted = masses(cache/"fold0",uid,BUDGET,role,True)
    if len(fitted)!=27 or bool((meta["period"]==3).any())==uncapped:
        raise ValueError("Wrong sample or ensemble")
    labels = [meta[k][role.panel] for k in ("mag","cluster","event")]
    with register():
        out,audit = issue(cache,uid,role,data,bank,*labels)
    if any(z.shape!=(len(role.test),3) or not np.isfinite(z).all() for z in out.values()):
        raise ArithmeticError("Missing forecast")
    save(cache,"forecasts",rows=role.test,**out)
    audit["network"] = fitted
    return uid,{k:v[role.test] for k,v in meta.items()},out,audit
