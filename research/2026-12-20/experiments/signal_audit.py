"""P87 and P88 together. No test outcomes in the policy or budget calculations."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.deadline_audit import read_rule
from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.law_audit import panel,prices
from experiments.law_groups import Counter
from experiments.menu_signal import components,issue,select
from experiments.metrics import event_avg
from experiments.progress_audit import endpoints
from experiments.prox_audit import calibrated
from experiments.replay import DURATIONS,THRESHOLDS
from experiments.replay_identity import file_id
from experiments.time_audit import STAGES


def score(ctx,t,refs,base,signal,output):
    y,hi,ev,seq = (ctx[k] for k in ("y","high","ev","seq"))
    np.testing.assert_array_equal(y>=t,hi)
    for j,d in enumerate(DURATIONS):
        b = base[:,j]
        old = abs(y-b)
        gate = signal[:,j]
        for method,x in output.items():
            z = x[:,j]
            err = abs(y-z)
            delta = err-old
            moved = z>b
            reach = hi&moved
            cost = (z-b).sum()
            gain = (z-b)[hi].sum()
            flips = sum(int(((z>=s)!=(b>=s)).sum()) for s in (3.95,4.,t-.05,t))
            if flips or (z<b).any() or (delta[hi]>0.).any() or np.any(moved&(b>=t)):
                raise ArithmeticError("Safety violation")
            np.testing.assert_allclose(delta[hi],(b-z)[hi],atol=1.e-12,rtol=0.)
            extra = dict(changed=int(moved.sum()),harmed=int((delta[hi]>0.).sum()),
                    helped=int((delta[hi]<0.).sum()),flips=flips,moved=cost,high_gain=gain,
                    changed_all=delta[moved].mean() if moved.any() else np.nan,
                    changed_high=delta[reach].mean() if reach.any() else np.nan,
                    per_unit=-delta.sum()/cost if cost>0. else np.nan,
                    high_per_unit=gain/cost if cost>0. else np.nan,
                    reached_events=len(np.unique(ev[reach])),reached_groups=len(np.unique(seq[reach])),
                    rejected=int(gate.sum()),high_rejected=int((gate&hi).sum()),
                    rejected_events=len(np.unique(ev[gate&hi])),rejected_groups=len(np.unique(seq[gate&hi])),
                    all_events=len(np.unique(ev)),high_events=len(np.unique(ev[hi])),
                    high_groups=len(np.unique(seq[hi])),**cvar_band(err,old))
            for label in ("P82","mix","pool","eqdgr"):
                r = b if label=="P82" else refs[label][:,j]
                diff = err-abs(y-r)
                a,h = diff.mean(),diff[hi].mean()
                # All movement, alarm and CVaR columns are relative to P82 only.
                yield dict(seconds=d,method=method,reference=label,
                           records=len(y),high=int(hi.sum()),MAE=err.mean(),tail_MAE=err[hi].mean(),
                           d_MAE=a,d_tail=h,point_pass=a<=0. and h<0.,
                           event_d=event_avg(diff,ev),event_high=event_avg(diff[hi],ev[hi]),
                           **{("vs82_"+k):v for k,v in extra.items()})


def run(tag,stage,root,dest):
    t = CUTOFF[tag]
    ctx,refs,bank = endpoints(root,tag,stage)
    baseline = pd.read_csv(dest/"law"/stage/f"{tag}_counts.csv")
    sel = (baseline.catalogue==tag)&(baseline.stage==stage)
    truth = baseline[sel].set_index(["side","fold","seconds","tolerance"],verify_integrity=True)
    design = pd.read_csv(dest/"deadline"/stage/f"{tag}_design.csv")
    design = design[(design.catalogue==tag)&(design.stage==stage)].set_index(
                   ["fold","seconds"],verify_integrity=True)
    path = root/tag/("deadline_"+stage)
    with np.load(path/"predictions.npz") as f:
        np.testing.assert_array_equal(f["mix"],refs["mix"])
        prior = f["P82"]
    query = prices(t)
    cache = Counter(query)
    pstats,counts,out = [],[],{}
    done = np.zeros_like(prior,dtype=np.int8)
    gate = np.zeros_like(prior,dtype=bool)
    start = time.monotonic()
    for role,j,d,g,digest,cal in calibrated(root,dest,tag,stage,ctx,refs):
        te,ix,k = role.test,role.panel,role.testfold
        done[te,j] += 1
        ident = dict(catalogue=tag,stage=stage,seconds=d,fold=k)
        old = design.loc[k,d]
        if old.original!=digest or old.sha256!=file_id(path/f"f{k}_{d}.json"):
            raise ValueError("Wrong P82 fit")
        rule = read_rule(path,tag,stage,k,d,digest)
        held = bank["anchor"][te,j],bank["tilt"][te,j]
        a,v = cal[:2]
        b = rule.issue(a,a+g*(v-a))
        np.testing.assert_allclose(rule.issue(held[0],bank["full"][te,j]),prior[te,j],
                                   atol=1.e-12,rtol=0.)
        estimates = panel(cal[:2],held,ctx["y"][ix],role.weights,query)
        cards,controls = [],[]
        for raw,pair,r in zip(estimates,(cal[:2],held),(b,prior[te,j])):
            acts = raw[:,0]
            cards.append(cache.evaluate(acts))
            controls.append(components(*pair,r,acts,query,t))
        options,log = issue(controls[0],role.weights,cards[0],controls[1],cards[1],t)
        gate[te,j] = select(cards[1])[0]
        pstats.append(dict(**ident,**log))
        for name,value in options.items():
            if name not in out:
                out[name] = np.full_like(prior,np.nan)
            out[name][te,j] = value
        for side,m,ids in zip(("calibration","held"),cards,(ix,te)):
            high = ctx["high"][ids]
            for col,tol in enumerate(("exact","point01")):
                reference = truth.loc[side,k,d,tol]
                rejected = m[:,col]!=1
                if (int(reference.rows)!=len(ids) or int(reference.queries)!=len(query)
                        or int(reference.rejected)!=rejected.sum()
                        or int(reference.high_rejected)!=(rejected&high).sum()):
                    raise ArithmeticError("P86 mismatch")
                if side=="held":
                    for n in np.unique(m[:,col]):
                        take = m[:,col]==n
                        counts.append(dict(**ident,tolerance=tol,distributions=n,records=take.sum(),
                                           high=(take&high).sum()))
        print(tag,stage,k,d,len(cache.seen),round(time.monotonic()-start,2),flush=True)
    if (not (done==1).all() or not np.isfinite(prior).all()
            or not all(np.isfinite(x).all() for x in out.values())):
        raise ValueError("Invalid outer predictions")
    frame = pd.DataFrame(score(ctx,t,refs,prior,gate,out)).assign(catalogue=tag,stage=stage)
    for study,suffix,rows in (("law_size","size",counts),("signal","decisions",pstats),
                              ("signal","scores",frame)):
        folder = dest/study/stage
        folder.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rows).to_csv(folder/f"{tag}_{suffix}.csv",index=False)
    print(frame[(frame.method=="P88")&(frame.reference=="P82")][
          ["seconds","d_MAE","d_tail","point_pass","vs82_changed","vs82_helped"]].to_string(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--stage",choices=STAGES,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for name in args.tags:
            run(name,args.stage,args.root,args.dest)
