"""P145 secondary study. All references use the previously fixed test rows."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments import mla_fit as us
from experiments import mla_forecast as mla
from experiments import yardstick_audit as audit
from experiments.bank_report import report
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.exchange_policy import MAIN, CHECKS, train, view
from experiments.knet_score import context
from experiments.mla_complete import EXTRA, MODEL
from experiments.mla_score import views
from experiments.paired_profiles import comparisons
from experiments.replay import DURATIONS, THRESHOLDS, median


def fitted(tag,role,panel,test,local,y,seq,j,batch=8192):
    """Only the outer calibration role can supply labels to this function."""
    t = CUTOFF[tag]
    n = len(role.panel)
    if (np.shape(y)!=(n,) or np.shape(seq)!=(n,) or batch<1 or not len(role.test)
            or np.intersect1d(role.test,role.panel).size):
        raise ValueError("Distinct aligned calibration and test sets required")
    def make(bank,ix,sl):
        b = audit.prepare(tag,bank,local,ix,j,sl)
        return b,view(b,t,local[0][ix[sl]],local[1][ix[sl],j])
    op,logs = train(*make(panel,role.panel,slice(None)),y,role.weights,seq,t)
    out = {k:np.empty(len(role.test)) for k in (*MAIN,*CHECKS)}
    err = 0.
    for i in range(0,len(role.test),batch):
        sl = slice(i,i+batch)
        x,core = make(test,role.test,sl)
        a = op.predict(x,core)
        one = op.predict(x.part([0]),{k:v[[0]] for k,v in core.items()})
        for k in out:
            np.testing.assert_allclose(a[k][0],one[k][0],atol=1.e-9,rtol=0.)
            err = max(err,abs(a[k][0]-one[k][0]))
            out[k][sl] = a[k]
    return out,[dict(**row,fold=role.testfold,seconds=DURATIONS[j],scalar_check=err)
                for row in logs]


def forecast(tag,scale,refs,y,seq,local,folds):
    # Some chronological and rotated evaluations save only their test subset.
    # The full role indices address original data and te addresses the output.
    n = len(refs["mix"])
    seen = np.zeros(n,int)
    logs = []
    forecasts = {key:np.full((n,3),np.nan) for key in (*MAIN,*CHECKS)}
    start = monotonic()
    for role,te,panel,test in folds:
        ix = role.panel
        if (te.shape!=role.test.shape or np.intersect1d(seq[ix],seq[role.test]).size
                or np.any((te<0)|(te>=n))):
            raise ValueError("Invalid test map or overlapping earthquake sequences")
        np.testing.assert_array_equal(test[1],refs["mix"][te])
        np.testing.assert_array_equal(test[2],refs["eqdgr"][te])
        for j in range(3):
            new,rows = fitted(tag,role,panel,test,local,y[ix],seq[ix],j)
            logs.extend(rows)
            for key in forecasts:
                forecasts[key][te,j] = new[key]
            print(tag,scale,role.testfold,DURATIONS[j],round(monotonic()-start,2),flush=True)
        np.add.at(seen,te,1)
    if not np.all(seen==1) or not all(np.isfinite(a).all() for a in forecasts.values()):
        raise ArithmeticError("Incomplete forecast coverage")
    for k in CHECKS:
        np.testing.assert_allclose(forecasts.pop(k),refs[k],atol=1.e-9,rtol=0.)
    return forecasts,pd.DataFrame(logs)


def compare(tag,scale,dest,ctx,refs,out):
    counts = {k:15 for k in out}
    report(tag,scale,ctx,refs,out,counts,dest,MAIN)
    pairs = pd.DataFrame(comparisons(tag,ctx,out,MAIN[:1],MAIN[1:]))
    pairs.insert(1,"scale",scale)
    pairs.to_csv(dest/f"{tag}_substitution.csv",index=False,float_format="%.17g")
    # Independent recomputation of both error columns on the original outcomes.
    ledger = pd.read_csv(dest/f"{tag}_ledger.csv")
    for key,v in out.items():
        loss = np.abs(v-ctx["y"][:,None])
        rows = ledger[ledger.method==key].sort_values("seconds")
        np.testing.assert_array_equal(rows.seconds.to_numpy(),DURATIONS)
        np.testing.assert_allclose(rows.MAE.to_numpy(),loss.mean(0),atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(rows.tail_MAE.to_numpy(),loss[ctx["high"]].mean(0),
                                   atol=1.e-10,rtol=0.)


def references(root,tag,scale,refs):
    if tag==audit.TAG:
        files = (root/tag/scale/"forecasts.npz",)
    elif scale=="archive":
        suffix = "" if tag=="ceed_local" else "_prefix"
        files = tuple(root/tag/f"{k}{suffix}.npz" for k in ("compact","connections"))
    else:
        files = (root/"fresh"/scale/tag/"forecasts_matched.npz",)
    result = dict(refs)
    for file in files:
        with np.load(file) as z:
            for name in ("mix","P58"):
                np.testing.assert_array_equal(z[name],result[name])
            for name in ("P58_tilt","P58_half","P66","ordinary"):
                if name in z:
                    result[name] = z[name]
    if not {"P58_tilt","P58_half","P66","ordinary"}<=result.keys():
        raise ValueError("Missing comparator")
    with np.load(root/"yardstick"/scale/tag/"selected.npz") as z:
        result.update({key:z[key] for key in CHECKS})
    return result


def save_outputs(root,dest,tag,scale,out,log):
    directory = root/"exchange"/scale/tag
    directory.mkdir(parents=True,exist_ok=True)
    save(directory,"predictions",**out)
    (dest/scale).mkdir(exist_ok=True,parents=True)
    log.to_csv(dest/scale/f"{tag}_decisions.csv",index=False,float_format="%.17g")


def evaluate(root,study,tag,scale,dest):
    feed = (audit.japan(root/tag,study,scale) if tag==audit.TAG
            else audit.source(root,tag,scale))
    ctx,base,*data = feed
    refs = references(root,tag,scale,base)
    out,log = forecast(tag,scale,refs,*data)
    save_outputs(root,dest,tag,scale,out,log)
    compare(tag,scale,dest/scale,ctx,refs,out)


def usgs(study,uncapped,dest):
    root,pins = (MODEL,EXTRA) if uncapped else (us.ROOT,us.PUBLIC)
    scale = "uncapped" if uncapped else "capped"
    uid,meta,role = us.check(root,study,pins)
    place = root/us.SPLIT
    bank,items = mla.masses(place/"fold0",uid,us.BUDGET,role,True)
    if len(items)!=27:
        raise ValueError("Incomplete USGS run")
    local = mla.signals(root/"data",meta["station"],meta["family"],meta["static"])[1:]
    n = len(role.panel)
    h = mla.pool(bank,slice(None))
    r,e = (median(bank[k]) for k in ("mix","eqdgr"))
    rows = role.test
    parts = [(role,np.arange(len(rows)),(h[:n],r[:n],e[:n]),(h[n:],r[n:],e[n:]))]
    with np.load(place/"forecasts.npz") as z:
        np.testing.assert_array_equal(z["rows"],rows)
        refs = {k:z[k] for k in ("mix","eqdgr","pool","P58","P66","P58_half","P58_tilt",
                                  "ordinary","free15","P137",*CHECKS)}
    out,log = forecast(us.TAG,scale,refs,meta["mag"],meta["cluster"],local,parts)
    save_outputs(root.parent,dest,us.TAG,scale,out,log)
    test = {k:v[rows] for k,v in meta.items()}
    for name,data,mask in views(test,uncapped):
        ctx = context(data,np.zeros(mask.sum(),int),us.T)
        compare(us.TAG,name,dest/name,ctx,{k:v[mask] for k,v in refs.items()},
                {k:v[mask] for k,v in out.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local",audit.TAG,us.TAG))
    p.add_argument("--scale",choices=("archive","pilot","full",*audit.SPLITS,
                                      "capped","uncapped"),required=True)
    p.add_argument("--study",type=Path)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results/exchange"))
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for name in args.tags:
            if name==us.TAG:
                if args.scale not in ("capped","uncapped") or args.study is None:
                    p.error("Use --study and --scale capped or uncapped")
                with mla.register():
                    usgs(args.study,args.scale=="uncapped",args.dest)
            elif name==audit.TAG:
                if args.scale not in audit.SPLITS or args.study is None:
                    p.error("Use --study and --scale time or rotate")
                with audit.register(audit.T):
                    evaluate(args.root,args.study,name,args.scale,args.dest)
            else:
                if (args.scale not in ("archive","pilot","full") or
                        (name=="ceed_local" and args.scale!="archive")):
                    p.error("No such catalogue/split combination")
                evaluate(args.root,args.study,name,args.scale,args.dest)
