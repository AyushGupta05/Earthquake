"""P185 and P189. Earthquake comparisons using calibrated evidence thresholds."""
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
from experiments.exchange_audit import references
from experiments.exchange_policy import MAIN, CHECKS, NAMES, view
from experiments.ledger import record
from experiments.menu_policy import gain_audit
from experiments.switch_policy import fit, ORIGINAL, PROGRAMS
from experiments.knet_score import context
from experiments.mla_complete import EXTRA, MODEL
from experiments.mla_score import views
from experiments.paired_profiles import comparisons
from experiments.replay import DURATIONS, THRESHOLDS, median


def predict(tag,role,panel,test,signals,y,seq,j,refs,te,batch=8192, program=ORIGINAL):
    """The fit receives no test outcome or test sequence identifier."""
    t = CUTOFF[tag]
    n = len(role.panel)
    if (np.shape(y)!=(n,) or np.shape(seq)!=(n,) or batch<1 or not len(role.test)
            or np.intersect1d(role.test,role.panel).size):
        raise ValueError("Need separate calibration and test roles")

    def features(bank,ix,sl):
        b = audit.prepare(tag,bank,signals,ix,j,sl)
        return b,view(b,t,signals[0][ix[sl]],signals[1][ix[sl],j])

    op,logs,checks = fit(*features(panel,role.panel,slice(None)),y,role.weights,seq,t,program)
    points = {k:np.empty(len(role.test)) for k in program.names}
    q = np.empty((len(role.test),len(NAMES)))
    error = 0.
    for i in range(0,len(role.test),batch):
        sl = slice(i,i+batch)
        b,x = features(test,role.test,sl)
        q[sl],a = op.predict(b,x)
        one,single = op.predict(b.part([0]),{k:v[[0]] for k,v in x.items()})
        np.testing.assert_allclose(q[i],one[0],atol=1.e-9,rtol=0.)
        for k in a:
            np.testing.assert_allclose(a[k][0],single[k][0],atol=1.e-9,rtol=0.)
            error = max(error,abs(a[k][0]-single[k][0]))
            if k in program.names:
                points[k][sl] = a[k]
            else:
                np.testing.assert_allclose(a[k],refs[k][te[sl],j],atol=1.e-9,rtol=0.)
    return op,points,q,logs,checks,error


def forecast(tag,scale,refs,y,seq,signals,folds,masks,program=ORIGINAL):
    n = len(refs["mix"])
    seen = np.zeros(n,int)
    logs,checks,risks = [],[],[]
    estimates = {k:np.full((n,3),np.nan) for k in program.names}
    start = monotonic()
    for role,te,panel,test in folds:
        ix = role.panel
        if (te.shape!=role.test.shape or np.intersect1d(seq[ix],seq[role.test]).size
                or np.any((te<0)|(te>=n))):
            raise ValueError("Invalid mapping or a shared sequence")
        np.testing.assert_array_equal(test[1],refs["mix"][te])
        np.testing.assert_array_equal(test[2],refs["eqdgr"][te])
        for j,seconds in enumerate(DURATIONS):
            meta = dict(fold=role.testfold,seconds=seconds)
            op,points,q,entries,cert,err = predict(tag,role,panel,test,signals,y[ix],
                                                    seq[ix],j,refs,te,program=program)
            for k in estimates:
                estimates[k][te,j] = points[k]
            # Only measure the trial errors after all forecasts in the
            # current outer fold at this deadline have been issued.
            for name,mask in masks.items():
                use = mask[te]
                if not use.any():
                    continue
                target = gain_audit(op,q[use],y[role.test[use]])
                risks.extend(dict(scale=name,**meta,**line) for line in target)
            logs.extend(dict(**meta,scalar_check=err,**line) for line in entries)
            checks.extend(dict(**meta,**line) for line in cert)
            del q
            print(tag,scale,role.testfold,seconds,round(monotonic()-start,2),flush=True)
        np.add.at(seen,te,1)
    if not np.all(seen==1) or not all(np.isfinite(x).all() for x in estimates.values()):
        raise ArithmeticError("Incomplete forecast coverage")
    return estimates,pd.DataFrame(logs),pd.DataFrame(checks),pd.DataFrame(risks)


def write(folder,tag,name,rows):
    folder.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(folder/f"{tag}_{name}.csv",index=False,float_format="%.17g")


def compare(tag,scale,dest,ctx,refs,out,risks,program=ORIGINAL):
    folder = dest/scale
    report(tag,scale,ctx,refs,out,{k:15 for k in out},folder,program.names[:1])
    lines = []
    for method in program.names[1:]:
        for j,d in enumerate(DURATIONS):
            row = record(tag,method,d,out[method][:,j],refs["mix"][:,j],ctx)
            row.update(scale=scale,models=15,historical=scale=="archive" and tag!="ceed_local")
            lines.append(row)
    write(folder,tag,"other",lines)
    direct = pd.DataFrame(comparisons(tag,ctx,out,program.names[:1],program.names[1:]))
    direct.insert(1,"scale",scale)
    write(folder,tag,"direct",direct)
    selected = risks[risks.scale==scale]
    write(folder,tag,"gains",selected)
    # High gains are numerators divided by all records, even when a
    # particular evaluation fold has no high observations.
    for name,value in {**out,**{k:refs[k] for k in MAIN}}.items():
        delta = np.abs(refs["mix"]-ctx["y"][:,None])-np.abs(value-ctx["y"][:,None])
        high = ctx["high"]
        for j,d in enumerate(DURATIONS):
            rows = selected[(selected.method==name)&(selected.seconds==d)]
            if rows.test.sum()!=len(high) or rows.test_high.sum()!=high.sum():
                raise ArithmeticError("Disagreement about test support")
            means = np.average(rows[["actual_point","actual_point_high"]],axis=0,weights=rows.test)
            expected = [delta[:,j].mean(),(delta[:,j]*high).mean()]
            np.testing.assert_allclose(means,expected,atol=1.e-10,rtol=0.)


def measure(root,dest,tag,scale,ctx,refs,y,seq,signals,folds,subsets=None,*,program=ORIGINAL):
    with np.load(root/"exchange"/scale/tag/"predictions.npz") as z:
        refs = {**refs,**{name:z[name] for name in MAIN}}
    if set(program.names)&refs.keys():
        raise ValueError("A menu method was used as a reference")
    if subsets is None:
        masks = {scale:np.ones(len(refs["mix"]),bool)}
    else:
        masks = {k:mask for k,_,mask in subsets}
    out,logs,stats,risks = forecast(tag,scale,refs,y,seq,signals,folds,masks,program)
    store = root/(program.folder+"_risk")/scale/tag
    store.mkdir(exist_ok=True,parents=True)
    # When earlier runs exist, require the same test decisions as those runs.
    for source, label in (("predictable_risk", "P153"), ("restart_risk", "P172"),
                          ("leave_risk", "P177"),
                          *((p.folder+"_risk", p.primary) for p in program.previous)):
        path = root/source/scale/tag/"predictions.npz"
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_allclose(out[label], z[label], atol=1.e-9, rtol=0.)
    save(store, "predictions", **{program.primary:out[program.primary]})
    write(dest/scale,tag,"decisions",logs)
    write(dest/scale,tag,"checks",stats)
    if subsets is None:
        compare(tag,scale,dest,ctx,refs,out,risks,program)
        return
    for name,data,mask in subsets:
        one = context(data,np.zeros(mask.sum(),int),us.T)
        compare(tag,name,dest,one,{k:v[mask] for k,v in refs.items()},
                {k:v[mask] for k,v in out.items()},risks,program)


def evaluate(root,study,tag,scale,dest,program=ORIGINAL):
    feed = (audit.japan(root/tag,study,scale) if tag==audit.TAG
            else audit.source(root,tag,scale))
    ctx,base,*data = feed
    refs = references(root,tag,scale,base)
    measure(root,dest,tag,scale,ctx,refs,*data,program=program)


def usgs(study,uncapped,dest,program=ORIGINAL):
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
    test = {k:v[rows] for k,v in meta.items()}
    measure(root.parent,dest,us.TAG,scale,None,refs,meta["mag"],meta["cluster"],local,
            parts,list(views(test,uncapped)),program=program)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local",audit.TAG,us.TAG))
    p.add_argument("--scale",choices=("archive","pilot","full",*audit.SPLITS,
                                      "capped","uncapped"),required=True)
    p.add_argument("--study",type=Path)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path)
    p.add_argument("--program",choices=tuple(PROGRAMS),default="switch")
    args = p.parse_args()
    program = PROGRAMS[args.program]
    dest = args.dest or Path("results")/(program.folder+"_risk")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for name in args.tags:
            if name==us.TAG:
                if args.scale not in ("capped","uncapped") or args.study is None:
                    p.error("Use --study and --scale capped or uncapped")
                with mla.register():
                    usgs(args.study,args.scale=="uncapped",dest,program)
            elif name==audit.TAG:
                if args.scale not in audit.SPLITS or args.study is None:
                    p.error("Use --study and --scale time or rotate")
                with audit.register(audit.T):
                    evaluate(args.root,args.study,name,args.scale,dest,program)
            else:
                if (args.scale not in ("archive","pilot","full") or
                        (name=="ceed_local" and args.scale!="archive")):
                    p.error("No such catalogue/split combination")
                evaluate(args.root,args.study,name,args.scale,dest,program)
