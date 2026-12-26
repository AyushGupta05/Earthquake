"""P130. Transport frozen calibration procedures to Japanese data at T=6."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bag_audit import procedure as grouped
from experiments.boundary_audit import changes
from experiments.compact import keys
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.exposure import dense_pair
from experiments.exposure_guard import index_sizes
from experiments.fresh_score import masses, calibrate, points
from experiments.knet_fit import check, BUDGET, TAG, T, SPLITS, ROOT
from experiments.ledger import record
from experiments.paired_profiles import comparisons
from experiments.replay import THRESHOLDS, DURATIONS
from experiments.replay_identity import file_id
from experiments.retained_audit import procedure as retained
from experiments.screen import HEADS
from experiments.spectral import descriptors
from experiments.weak_motion import describe

FOCUS = ("P58","P66","P122","P122_half","P122_whole","P127_6","P127_15")
REFERENCES = ("mix","pool","eqdgr","free15","ordinary","P58",
              "P58_anchor","P58_tilt","P58_half","P58_unwarped")
CUTS = (6,5,7)


@contextmanager
def register(t):
    """Temporarily provide a separate catalogue key to existing study functions."""
    if TAG in CUTOFF or TAG in THRESHOLDS:
        raise ValueError("Conflicting catalogue definition")
    CUTOFF[TAG] = THRESHOLDS[TAG] = t
    try:
        yield
    finally:
        del CUTOFF[TAG], THRESHOLDS[TAG]


def features(raw, sec):
    x = raw[:,:,:100*sec].astype(float)
    return (descriptors(x,sec).astype("f4"),
            describe(x, np.ones(len(x),bool)).astype("f4"))


def signals(folder, meta):
    raw = np.load(folder/"prefix.npy", mmap_mode="r")
    site = keys(meta["station"],meta["family"])
    spec, u = [], []
    for d in DURATIONS:
        a, b = zip(*(features(raw[i:i+1024],d) for i in range(0,len(raw),1024)))
        spec.append(np.concatenate(a))
        u.append(np.concatenate(b))
    return site,meta["static"],np.stack(spec,1),np.stack(u,1)


def protected(cache, uid, role, y, panel, held):
    """The later teacher and labels refer only to examples on the decision panel."""
    logs, extra = [], {}
    for j, d in enumerate(DURATIONS):
        def add(name, a):
            extra.setdefault(name,np.full((len(role.test),3),np.nan))[:,j] = a
        base = panel[j]["mix"]
        r = held[j]["mix"]
        ident = dict(catalogue=TAG,fold=role.testfold,seconds=d,source=uid)
        v = held[j]["P58"]
        out, rows = retained(cache/f"retained_{d}.json",dict(**ident,models=15),T,
                    (base,panel[j]["P58"],y,role.weights),(r,v))
        for name in ("P122","whole","half"):
            add("P122" if name=="P122" else "P122_"+name,out[name])
        logs.extend(dict(**row,policy="P122") for row in rows)
        for n, key in ((6,"eqdgr"),(15,"P58")):
            cal = base,panel[j][key],panel[j]["pool"],panel[-1]["pool"],y,role.weights
            pred, rows = grouped(cache/f"grouped_{n}_{d}.json",dict(**ident,models=n),
                                 T,cal,(r,held[j][key]))
            for name, a in pred.items():
                add(f"P127_{n}"+("" if name=="P127" else "_"+name),a)
            logs.extend(dict(**row,policy="P127") for row in rows)
    return extra, logs


def apply(cache, uid, role, data, bank, y, seq, ev):
    """Pass only decision-panel labels, sequences and events to the fitting routines."""
    site, station, spec, u = data
    ix, te = role.panel,role.test
    draws = {name:bank[name][:len(ix)] for name in HEADS}
    cal = (y,role.weights,seq,ev,site[ix],station[ix],spec[ix],u[ix])
    model, support, students, info = calibrate(TAG,role,draws,cal,cache)

    def evaluate(n, ids):
        return [points(model,support,students,data,bank,n,ids,0,len(ids),j) for j in range(3)]

    panel = evaluate(0,ix)
    held = evaluate(len(ix),te)
    chosen = (*HEADS,"free15","pool","ordinary","P58","P58_anchor","P58_tilt","P66",
              "P58_half","P58_unwarped","P58_fixed","P58_alarm","P58_cap")
    forecasts = {k:np.column_stack([row[k] for row in held]) for k in chosen}
    extra, logs = protected(cache/f"fold{role.testfold}",uid,role,y,panel,held)
    forecasts.update(extra)
    # Verify a subset against the single-prefix scalar decision interface.
    errors = []
    for j, d in enumerate(DURATIONS):
        delta = []
        for i in np.linspace(0,len(te)-1,min(32,len(te)),dtype=int):
            p = {h:bank[h][len(ix)+i:len(ix)+i+1,j] for h in HEADS}
            row = te[i:i+1]
            z = model.correct(p,d,station[row],spec[row,j],u[row,j],site[row],True)
            delta.append(abs(z["P58"][0]-forecasts["P58"][i,j]))
        if not np.isfinite(delta).all() or max(delta) > 1.e-6:
            raise ArithmeticError("The scalar P58 decision disagrees with the batch")
        errors.append(dict(fold=role.testfold,seconds=d,n=len(delta),max_abs=max(delta)))
    return forecasts, info, logs, errors


def predict(root, split, study):
    cache = root/split
    uid, meta, assignments = check(root,study,split)
    data = signals(root/"data",meta)
    y = meta["mag"].astype(float)
    arrays = {}
    counts = np.zeros(len(y),int)
    fold = np.full(len(y),-1,int)
    audit = dict(network=[],decision=[],policy=[],single=[])
    with register(T):
        for role in assignments:
            k = role.testfold
            bank, fitted = masses(cache/f"fold{k}",uid,BUDGET,role,True)
            if len(fitted) != 27:
                raise ArithmeticError("An ensemble is missing")
            ix, te = role.panel,role.test
            values, info, logs, single = apply(cache,uid,role,data,bank,y[ix],
                                            meta["cluster"][ix],meta["event"][ix])
            for name, v in values.items():
                if v.shape != (len(te),3):
                    raise ValueError("Expected three estimates per recording")
                arrays.setdefault(name,np.full((len(y),3),np.nan))[te] = v
            counts[te] += 1
            fold[te] = k
            audit["network"].extend(fitted)
            audit["decision"].extend(info)
            audit["policy"].extend(logs)
            audit["single"].extend(single)
            print("complete",split,k,flush=True)
    mask = meta["period"] == 2 if split == "time" else np.ones(len(y),bool)
    if not np.array_equal(counts, mask.astype(int)):
        raise ArithmeticError("Unexpected evaluation set")
    out = {name:a[mask] for name,a in arrays.items()}
    if any(not np.isfinite(a).all() for a in out.values()):
        raise ArithmeticError("Missing forecast")
    save(cache,"forecasts",rows=np.flatnonzero(mask),fold=fold[mask],**out)
    audit["replay"] = [dict(series=split,training=uid,
                            scores=file_id(cache/"forecasts.npz"),code=file_id(Path(__file__)))]
    return {k:v[mask] for k,v in meta.items()},fold[mask],out,audit


def context(meta, fold, threshold):
    ev, sta, seq = (meta[k] for k in ("event","station","cluster"))
    y = meta["mag"].astype(float)
    high = y >= threshold
    if np.unique(seq[high]).size < 2:
        raise ValueError("Cannot estimate sequence uncertainty")
    return dict(y=y,fold=fold,ev=ev,seq=seq,n=index_sizes(ev,fold),high=high,
                keep=np.ones(len(y),bool),pair=dense_pair(ev,sta),station=sta,
                all_events=len(np.unique(ev)))


def networks(name):
    return 3 if name in HEADS else 6 if name.startswith("P127_6") else 15


def summaries(meta, fold, out):
    ledger, pairs, alerts, controls, events = [],[],[],[],[]
    for t in CUTS:
        ctx = context(meta,fold,t)
        high, y = ctx["high"], ctx["y"]
        with register(t):
            for j, d in enumerate(DURATIONS):
                err = {k:abs(v[:,j]-y) for k,v in out.items()}
                r = out["mix"][:,j]
                for key, a in out.items():
                    line = record(TAG,key,d,a[:,j],r,ctx)
                    line.update(historical=False,models=networks(key),
                                exact_harm=int((err[key][high]>err["mix"][high]).sum()))
                    ledger.append(line)
                    if t == T and key.startswith(("P122","P127")):
                        if (line["exact_harm"] or any(np.any((a[:,j]>=k)!=(r>=k))
                                                     for k in (3.95,4.,T-.05,T))):
                            raise ArithmeticError("Protected proposal broke a guarantee")
                    facts = dict(method=key,seconds=d,threshold=t)
                    for ref in REFERENCES:
                        delta = err[key]-err[ref]
                        all_d, tail_d = delta.mean(),delta[high].mean()
                        controls.append(dict(**facts,reference=ref,d_MAE=all_d,d_tail=tail_d,
                                             point_pass=all_d<=0. and tail_d<0.))
                    for cut in ((4,t) if t==T else (t,)):
                        alerts.append(dict(**facts,**changes(a[:,j],r,y,cut,cut)))
                    if key in (*FOCUS,*REFERENCES) and t == T:
                        for event in np.unique(ctx["ev"][high]):
                            take = ctx["ev"]==event
                            events.append(dict(**facts,event=int(event),n=int(take.sum()),
                                   magnitude=y[take][0],mae=err[key][take].mean(),
                                   bias=(a[take,j]-y[take]).mean(),reference_mae=err["mix"][take].mean(),
                                   worsened=int((err[key][take]>err["mix"][take]).sum())))
            keep = {k:out[k] for k in dict.fromkeys((*FOCUS,*REFERENCES))}
            pairs.extend(dict(**row,threshold=t) for row in comparisons(TAG,ctx,keep,FOCUS,REFERENCES))
    return dict(ledger=ledger,paired=pairs,alerts=alerts,controls=controls,events=events)


def run(root, split, study, dest):
    meta, fold, out, audit = predict(root,split,study)
    audit.update(summaries(meta,fold,out))
    target = dest/split
    target.mkdir(parents=True,exist_ok=True)
    for key, rows in audit.items():
        pd.DataFrame(rows).to_csv(target/(key+".csv"),index=False,float_format="%.17g")
    v = pd.DataFrame(audit["controls"])
    print(v[(v.method=="P58") & (v.threshold==T)].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study",type=Path)
    p.add_argument("split",choices=SPLITS)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--dest",type=Path,default=Path("results/knet"))
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(a.root,a.split,a.study,a.dest)
