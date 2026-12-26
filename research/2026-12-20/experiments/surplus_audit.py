"""Signed upgrades against the P15 and P11 incumbents with their own cost controls."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.coverage_audit import study_sample,load
from experiments.decision import CUTOFF
from experiments.ledger import context,record
from experiments.probe import design,fit
from experiments.projection import UniformBins
from experiments.quantile_rule import calibrated_rule,calibrated_fraction,calibration,ceiling
from experiments.replay import DURATIONS
from experiments.surplus_rule import bands,kink,floor


MAIN = {"P18":(4.,False,False), "P18_k1":(1.,False,False), "P18_k2":(2.,False,False),
        "P18_k8":(8.,False,False), "P18_k16":(16.,False,False),
        "P18_floor":(4.,False,True), "P18_up":(4.,True,False)}
PLAIN = {"P18_plain":(4.,False,False)}


def prepare(z):
    return SimpleNamespace(score=z.score,free=z.minimum-z.reference,sizes=z.lengths,
        prices=z.prices,credit=np.maximum(0.,z.credit+z.cost(z.template)))


def policy(z, w, keys):
    models, evidence = {}, []
    for name,(kappa,upward,minimum) in keys.items():
        offer = z.pieces(kappa,upward)
        rule, plan = offer.solve(w,minimum)
        a = offer.issue(rule)
        matched = float(np.average(offer.required,weights=w))
        change = np.average(z.cost(a)-z.cost(z.template),weights=w)
        if change>1.e-9 or abs(change-(plan.cost-matched))>1.e-9:
            raise ArithmeticError("Different training costs")
        evidence.append(dict(method=name,kappa=kappa,upward_only=upward,incumbent_paid=matched,
            floor_cost=plan.floor_cost,final_cost=plan.cost,ratio=plan.ratio,
            ratio_upper=plan.ceiling,opportunity=plan.targets[-1],largest=plan.targets.max(),
            min_prefix=(np.cumsum(np.add.reduceat(
                (w*kink(a-z.template,kappa))[np.argsort(-z.score,kind="stable")],
                np.r_[0,1+np.flatnonzero(np.diff(np.sort(z.score)[::-1])!=0.)]))/w.sum()).min(),
            teacher_bound=np.average(z.cost(z.template),weights=w),
            forecast_bound=np.average(z.cost(a),weights=w)))
        if evidence[-1]["min_prefix"]< -1.e-9:
            raise ArithmeticError("Violated a training prefix")
        models[name] = rule
    if "P18" in keys:
        models["direct"] = calibrated_rule(prepare(z),w,spend=1.)
    return models,evidence


def learn(p, r, t, spec, static, y, w, alert=True):
    f = UniformBins(p)
    x = design(f,r,t,spec,static)
    trained = fit(f,r,t,x,y,w,"P15",alert=alert)
    h,_ = trained.predict(f,x)
    return train_rules(f,h,r,t,w,trained,alert)


def train_rules(f,h,r,t,w,trained=None,alert=True):
    state, records = [], []
    for current,keys in ((h,MAIN),(f,PLAIN)):
        teacher,_,_ = calibration(current,r,t,alert=alert).solve(w)
        z = bands(current,r,t,teacher,alert=alert)
        models, evidence = policy(z,w,keys)
        records.extend(evidence)
        state.append((teacher,models))
    return (trained,state),records


def forecast(f, h, r, t, state, alert=True):
    out, info = {}, {}
    for (current,keys,label),(teacher,models) in zip(((h,MAIN,"P15"),(f,PLAIN,"P11")),state):
        z = bands(current,r,t,teacher,alert=alert)
        out[label] = z.template
        key = z.cost(z.template)
        info[label] = z.score,key
        for name,(kappa,upward,_) in keys.items():
            a = z.pieces(kappa,upward).issue(models[name])
            out[name] = a
            info[name] = z.cost(a)-key
        if label=="P15":
            d = prepare(z)
            amount = np.sum(calibrated_fraction(d,models["direct"])*z.lengths,axis=1)
            out["P18_direct"] = np.clip(z.minimum+amount,z.minimum,z.upper)
            out["P18_median"] = current.quantile(.5).clip(floor(r,t,alert),z.upper)
    return out,info


def batch(data, test, t, j, trained, state):
    pool,ref,spec,static = data
    pred = {}
    audit = {}
    for s in range(0,len(test),8192):
        ix = test[s:s+8192]
        block = slice(s,s+len(ix))
        f = UniformBins(pool(ix,j))
        r = ref[ix,j]
        x = design(f,r,t,spec[ix,j],static[ix])
        h,_ = trained.predict(f,x)
        out,info = forecast(f,h,r,t,state)
        for key,a in out.items():
            if key not in pred:
                pred[key] = np.empty(len(test))
            pred[key][block] = a
            if key not in info:
                continue
            parts = info[key] if isinstance(info[key],tuple) else (info[key],)
            if key not in audit:
                audit[key] = np.empty((len(parts),len(test)))
            for g,part in enumerate(parts):
                audit[key][g,block] = part
    return pred,audit


def diagnostic(y,r,t,out,info):
    high = y>=t
    for label,keys in (("P15",MAIN),("P11",PLAIN)):
        b = out[label]
        s,cost = info[label]
        order = np.argsort(-s,kind="stable")
        last = np.r_[np.flatnonzero(np.diff(s[order])!=0.),len(s)-1]
        for name,(kappa,_,_) in keys.items():
            a = out[name]
            worst = np.cumsum(kink(a-b,kappa)[order])[last]/len(y)
            gain = abs(y-b)-abs(y-a)
            yield dict(method=name,records=len(y),high=high.sum(),incumbent=label,
                 teacher_cost=cost.mean(),extra_cost=info[name][0].mean(),
                 prefix_min=worst.min(),prefix_ok=worst.min()>=-1.e-10,
                 extra_gain=gain.mean(),extra_high_sum=gain[high].sum(),
                 lowers=(a<r-1.e-8).sum(),lost_high=((a<b-1.e-8)&high).sum(),
                 helped_high=((a>b+1.e-8)&high).sum())


def check_table(tag,folder,stage,table):
    if stage=="archive":
        with np.load(folder/"probe.npz") as data:
            for key in ("P15","P11"):
                np.testing.assert_allclose(data[key],table[key],rtol=0.,atol=1.e-8)
    else:
        with np.load(folder/f"strict_{stage}_probe.npz") as data:
            np.testing.assert_allclose(data["P15"],table["P15"],rtol=0.,atol=1.e-8)
        other = np.load(folder/f"strict_{stage}_quantile_pool.npy")
        np.testing.assert_allclose(other,table["P11"],rtol=0.,atol=1.e-8)


def report(tag,ctx,table,folder,dest,label):
    t = CUTOFF[tag]
    check_table(tag,folder,label,table)
    ref = table["mix"]
    rows=[]
    for key,a in table.items():
        if key in ("mix","P11","P15"):
            continue
        if (not np.isfinite(a).all() or (a<floor(ref,t)-1.e-10).any()
                or (a>ceiling(ref,t)+1.e-10).any()
                or any(((a>=u)!=(ref>=u)).any() for u in (3.95,t-.05,t))):
            raise ArithmeticError("Threshold or maximum-harm condition failed")
        for j,sec in enumerate(DURATIONS[:ref.shape[1]]):
            b = table["P11" if key=="P18_plain" else "P15"][:,j]
            change = abs(a[:,j]-ctx["y"])-abs(b-ctx["y"])
            z = record(tag,key,sec,a[:,j],ref[:,j],ctx)
            z.update(extra_all=change.mean(), extra_high=change[ctx["high"]].mean())
            rows.append(z)
    suffix = "" if label=="archive" else "_"+label
    z = pd.DataFrame(rows)
    z.to_csv(dest/f"ledger_{tag}_surplus{suffix}.csv",index=False,float_format="%.16g")
    np.savez(folder/("surplus"+suffix+".npz"),**{k:v for k,v in table.items() if k not in ("P15","P11")})
    print(tag,label,z.groupby("method").agg(passed=("point_pass","sum"),robust=("profile_pass","sum"),
        mean=("d_MAE","mean"),high=("d_tail","mean"),harms=("tail_harmed","sum"),
        incumbent_all=("extra_all","mean"),incumbent_high=("extra_high","mean")).round(6).to_string())


def run(tag,root,dest,stages):
    ctx = context(tag,root)
    folder = root/tag
    t = CUTOFF[tag]
    y,fold = ctx["y"],ctx["fold"]
    original,static = study_sample(tag,root,ctx)
    data = {key:(*load(tag,root,key,static,len(y),original),static) for key in stages}
    pts = {key:dict(mix=v[1]) for key,v in data.items()}
    evidence, tests = [], []
    for k in range(5):
        with np.load(folder/"pricing"/f"panel{k}.npz") as z:
            tr,w,p,r = (z[key] for key in ("ix","weight","p","r"))
        if (fold[tr]==k).any():
            raise ValueError("Overlapping calibration and test rows")
        test = np.flatnonzero(fold==k)
        for j in range(max(v[1].shape[1] for v in data.values())):
            common = dict(catalogue=tag,fold=k,seconds=DURATIONS[j])
            (trained,state),records = learn(p[:,j],r[:,j],t,original[tr,j],static[tr],y[tr],w)
            evidence.extend(dict(**common,**d) for d in records)
            for label,v in data.items():
                base = v[1]
                if j>=base.shape[1]:
                    continue
                pred,info = batch(v,test,t,j,trained,state)
                diag = diagnostic(y[test],base[test,j],t,pred,info)
                tests.extend(dict(stage=label,**common,**d) for d in diag)
                for key,a in pred.items():
                    if key not in pts[label]:
                        pts[label][key] = np.full_like(base,np.nan)
                    pts[label][key][test,j] = a
        print(tag,"surplus",k,flush=True)
    for label,table in pts.items():
        report(tag,ctx,table,folder,dest,label)
    suffix = "" if "archive" in stages else "_"+("_".join(stages))
    pd.DataFrame(evidence).to_csv(dest/f"surplus_fit_{tag}{suffix}.csv",index=False)
    pd.DataFrame(tests).to_csv(dest/f"surplus_shift_{tag}{suffix}.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+", choices=tuple(CUTOFF))
    p.add_argument("--stages", nargs="+", choices=("archive","prefix","trigger"), default=["archive"])
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
