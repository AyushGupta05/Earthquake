"""Run P133 on the strict replay, disjoint retraining, California and Japan."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.coverage_audit import study_sample
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.knet_fit import TAG, T, BUDGET, SPLITS, check
from experiments.knet_score import signals, register, context
from experiments.fresh_score import masses
from experiments.metrics import event_avg
from experiments.mixture_audit import verify_split
from experiments.peer import motion
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.scale_audit import forecasts
from experiments.time_audit import assignments, bank_data, pool, pool_reference
from experiments.yardstick import CANDIDATES, OPTIONS, train, block, apply


SCORES = ("mix","pool","eqdgr")
MAIN = (*OPTIONS,"abs1","sq1","abs4","abs16","zero4","zero16")


def japan(root, study, split):
    uid, full, roles = check(root,study,split)
    path = root/split
    with np.load(path/"forecasts.npz") as z:
        ix = z["rows"]
        expected = np.sort(np.concatenate([r.test for r in roles]))
        np.testing.assert_array_equal(ix,expected)
        ctx = context({k:x[ix] for k,x in full.items()},z["fold"],T)
        refs = {k:z[k] for k in (*SCORES,"P58","ordinary","free15")}
    _,station,spec,u = signals(root/"data",full)

    def iterate():
        for role in roles:
            n = len(role.panel)
            bank,_ = masses(path/f"fold{role.testfold}",uid,BUDGET,role,True)
            h = pool(bank,slice(None))
            r,e = (median(bank[k]) for k in ("mix","eqdgr"))
            held = np.searchsorted(ix,role.test)
            np.testing.assert_array_equal(ix[held],role.test)
            for key,v in zip(SCORES,(r[n:],median(h[n:]),e[n:]),strict=True):
                np.testing.assert_array_equal(v,refs[key][held])
            yield role,held,(h[:n],r[:n],e[:n]),(h[n:],r[n:],e[n:])
    return ctx,refs,full["mag"].astype(float),full["cluster"],(station,spec,u),iterate()


def source(root, tag, scale):
    ctx, refs, _, _ = forecasts(root,tag,scale,15)
    spec, station = study_sample(tag,root,ctx)
    u,_ = motion(root/tag.split("_")[0],len(ctx["y"]))
    r,e = refs["mix"],refs["eqdgr"]
    roles,uid = assignments(root,tag,ctx,CUTOFF[tag],scale)

    def iterate():
        for role in roles:
            verify_split(ctx,role)
            (h,_,a,b),test = bank_data(root,tag,role,scale,r,e,uid)
            for i in range(0,len(role.test),8192):
                sl = slice(i,i+8192)
                for name,v in zip(SCORES,(test[1][sl],pool_reference(test[0][sl],tag),test[2][sl]),
                                  strict=True):
                    np.testing.assert_array_equal(v,refs[name][role.test[sl]])
            yield role,role.test,(h,a,b),test
    return ctx,refs,ctx["y"].astype(float),ctx["seq"],(station,spec,u),iterate()


def prepare(tag, bank, signals, rows, j, sl):
    station,spec,motion = signals
    h,r,e = bank
    part = rows[sl]
    mass = h[sl,j]
    return block(mass,r[sl,j],pool_reference(mass,tag),e[sl,j],CUTOFF[tag],
                 station[part],spec[part,j],motion[part,j])


def fold_fit(tag, role, panel, test, local, y, group, j, batch=8192):
    """The only supplied outcomes and group IDs belong to the calibration role."""
    k = role.testfold
    if len(y)!=len(role.panel) or len(group)!=len(role.panel):
        raise ValueError("Use calibration labels only")
    calibration = prepare(tag,panel,local,role.panel,j,slice(None))
    fit,rules,logs = train(calibration,y,role.weights,CUTOFF[tag],group)
    predictions = {key:np.empty(len(role.test)) for key in (*CANDIDATES,*OPTIONS)}
    for i in range(0,len(role.test),batch):
        sl = slice(i,i+batch)
        b = prepare(tag,test,local,role.test,j,sl)
        score = apply(fit,rules,b)
        if i == 0:
            one = apply(fit,rules,b.part(np.array([0])))
            for key,x in score.items():
                np.testing.assert_allclose(x[0],one[key][0],atol=1.e-10,rtol=0.)
        for key in predictions:
            predictions[key][sl] = score[key]
    return predictions,[dict(**row,fold=k,seconds=DURATIONS[j]) for row in logs]


def compare(tag, scale, ctx, refs, predictions):
    y,hi,ev = ctx["y"],ctx["high"],ctx["ev"]
    rows = []
    for j,d in enumerate(DURATIONS):
        p58 = abs(refs["P58"][:,j]-y)
        mix = abs(refs["mix"][:,j]-y)
        for key, values in predictions.items():
            loss = abs(values[:,j]-y)
            delta = loss-p58
            a,b = delta.mean(),delta[hi].mean()
            rows.append(dict(catalogue=tag,scale=scale,seconds=d,method=key,
                selected=key in OPTIONS,MAE=loss.mean(),high_MAE=loss[hi].mean(),
                d_mix_all=(loss-mix).mean(),d_mix_high=(loss-mix)[hi].mean(),
                mix_pass=(loss-mix).mean()<=0. and (loss-mix)[hi].mean()<0.,
                d_P58_all=a,d_P58_high=b,d_P58_low=delta[~hi].mean(),
                d_event_all=event_avg(delta,ev),d_event_high=event_avg(delta[hi],ev[hi]),
                beats_P58=a<=0. and b<0.,P58_wins=a>=0. and b>0.))
    return pd.DataFrame(rows)


def evaluate(root, study, tag, scale, dest):
    start = monotonic()
    if tag == TAG:
        feed = japan(root/TAG,study,scale)
    else:
        feed = source(root,tag,scale)
    ctx,refs,y,group,local,folds = feed
    seen = np.zeros(len(ctx["y"]),int)
    predictions = {k:np.empty((len(seen),3)) for k in (*CANDIDATES,*OPTIONS)}
    decisions = []
    for role,te,panel,held in folds:
        ix = role.panel
        for j in range(3):
            q, logs = fold_fit(tag,role,panel,held,local,y[ix],group[ix],j)
            for k in SCORES:
                np.testing.assert_allclose(q[k],refs[k][te,j],atol=1.e-7,rtol=0.)
            for name,x in q.items():
                predictions[name][te,j] = x
            decisions.extend(logs)
            print(tag,scale,role.testfold,DURATIONS[j],round(monotonic()-start,1),flush=True)
        seen[te] += 1
    if (not np.all(seen==1) or any(not np.isfinite(x).all() for x in predictions.values())):
        raise ArithmeticError("Overlapping or incomplete challenger predictions")
    dest = dest/scale
    dest.mkdir(exist_ok=True,parents=True)
    v = compare(tag,scale,ctx,refs,predictions)
    v.to_csv(dest/f"{tag}_direct.csv",index=False,float_format="%.17g")
    pd.DataFrame(decisions).to_csv(dest/f"{tag}_decisions.csv",index=False,float_format="%.17g")
    folder = root/"yardstick"/scale/tag
    folder.mkdir(exist_ok=True,parents=True)
    save(folder,"selected",**{k:predictions[k] for k in OPTIONS})
    others = {k:a for k,a in predictions.items() if k not in SCORES}
    report(tag,scale,ctx,refs,others,{k:15 for k in others},dest,MAIN)
    print(v[v.selected][["seconds","method","d_P58_all","d_P58_high","beats_P58","P58_wins"]]
          .to_string(index=False),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local",TAG))
    p.add_argument("--scale",choices=("archive","pilot","full",*SPLITS),required=True)
    p.add_argument("--study",type=Path)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results/yardstick"))
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for name in args.tags:
            if name==TAG:
                if args.scale not in SPLITS or args.study is None:
                    p.error("Japan needs --study and --scale time or rotate")
                with register(T):
                    evaluate(args.root,args.study,name,args.scale,args.dest)
            else:
                if args.scale in SPLITS or (name=="ceed_local" and args.scale!="archive"):
                    p.error("No such catalogue/split combination")
                evaluate(args.root,args.study,name,args.scale,args.dest)
