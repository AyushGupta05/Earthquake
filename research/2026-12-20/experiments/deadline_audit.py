"""P82. Fit within each calibration panel, persist each rule and evaluate all fold rows."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import keys
from experiments.connectivity import fit as support
from experiments.cost_audit import save
from experiments.deadline import Rule,assess
from experiments.decision import CUTOFF
from experiments.progress_audit import endpoints,score
from experiments.prox_audit import calibrated,predictor
from experiments.replay import DURATIONS,THRESHOLDS
from experiments.replay_identity import file_id
from experiments.survival_audit import model,sample,signals
from experiments.survival_station import single
from experiments.time_audit import assignments,STAGES


def scale(stage):
    v = stage.removeprefix("three-")
    return "archive" if v=="prefix" else v


def fit_all(a,ctx,refs,ctrl,folder,dest):
    tag,stage = a.tag,a.stage
    t = CUTOFF[tag]
    src = a.root/tag.split("_")[0]
    with np.load(src/"meta.npz") as z:
        sites = keys(z["station"],z["family"])
    out,design = {},[]
    counts = np.zeros(refs["mix"].shape,np.int8)
    for role,j,d,g,digest,cal in calibrated(a.root,a.original,tag,stage,ctx,refs):
        ix,te,k = role.panel,role.test,role.testfold
        if j==0:
            op,code = predictor(a.root,a.original,tag,stage,k)
            c = support(ctx["ev"][ix],sites[ix],ctx["high"][ix],role.weights).c
        if code!=digest or g!=op.g:
            raise ValueError("Base predictor changed")
        anchor,tilt,_ = cal
        full = anchor+g*(tilt-anchor)
        def graph(b,v,ids):
            step = np.array([op.epochs[d].moves.get(site,0.) for site in sites[ids]])
            return b+max(g,c*c)*(v-b)+c*step
        test = tuple(ctrl[name][te,j] for name in ("anchor","full","graph"))
        np.testing.assert_allclose(test[0]+g*(ctrl["tilt"][te,j]-test[0]),test[1],rtol=0.,atol=1.e-9)
        np.testing.assert_allclose(graph(test[0],ctrl["tilt"][te,j],te),test[2],rtol=0.,atol=1.e-9)
        values,rule,stats = assess(anchor,full,graph(anchor,tilt,ix),ctx["y"][ix],role.weights,
                                   ctx["seq"][ix],t,d,test)
        for name,pred in values.items():
            if name not in out:
                out[name] = np.full(refs["mix"].shape,np.nan)
            out[name][te,j] = pred
        counts[te,j] += 1
        info = dict(catalogue=tag,stage=stage,fold=k,seconds=d,protocol=82,original=digest)
        p = folder/f"f{k}_{d}.json"
        p.write_text(json.dumps(dict(**info,rule=rule.export()),allow_nan=False,separators=(",",":")))
        saved = Rule.restore(json.loads(p.read_text())["rule"])
        np.testing.assert_array_equal(saved.issue(*test[:2]),values["P82"])
        design.append(dict(**info,**stats,sha256=file_id(p)))
        print(tag,stage,k,d,stats["saturation"],flush=True)
    if not (counts==1).all():
        raise ValueError("Incomplete outer test set")
    refs.update(P78=out["prior"],conservative=ctrl["anchor"])
    save(folder,"predictions",mix=refs["mix"],**out)
    score(tag,stage,ctx,refs,out,dest,("P82",))
    pd.DataFrame(design).to_csv(dest/f"{tag}_design.csv",index=False,float_format="%.16g")
    return out["P82"]


def read_rule(folder,tag,stage,k,d,digest):
    data = json.loads((folder/f"f{k}_{d}.json").read_text())
    if (data["catalogue"],data["stage"],data["fold"],data["seconds"],data["protocol"],
            data["original"])!=(tag,stage,k,d,82,digest):
        raise ValueError("Unrecognized deployment policy")
    policy = Rule.restore(data["rule"])
    if policy.seconds!=d:
        raise ValueError("Wrong deadline")
    return policy


class Station:
    def __init__(self,a,k,folder):
        self.model,self.base,self.kind = model(a,folder,scale(a.stage),k)
        _,digest = predictor(a.root,a.original,a.tag,a.stage,k)
        self.rules = {d:read_rule(folder,a.tag,a.stage,k,d,digest) for d in DURATIONS}

    def details(self,wave,factors,station,seconds,accelerometer,site=None):
        p = single(self.model,wave,factors,station,seconds,accelerometer,site,self.kind)
        z = self.base.epochs[seconds].estimate(*p,self.base.g,True)
        x,y = z["P58_anchor"],z["P58"]
        return float(self.rules[seconds].issue(x,y)[0]),float(x[0]),float(y[0])

    def forecast(self,wave,factors,station,seconds,accelerometer,site=None):
        return self.details(wave,factors,station,seconds,accelerometer,site)[0]


def replay(a,ctx,ctrl,folder,dest,decision):
    tag,stage = a.tag,a.stage
    one = signals(a.root,tag,ctx,a.study)[-1]
    roles,_ = assignments(a.root,tag,ctx,CUTOFF[tag],scale(stage))
    rng = np.random.default_rng(20049)
    summary = []
    for role in roles:
        k = role.testfold
        issued = Station(a,k,folder)
        ix = role.test[sample(role,issued.kind,rng,a.samples)]
        for j,d in enumerate(DURATIONS):
            rows = []
            for i in ix:
                args = one(i,d)
                start = perf_counter_ns()
                z,x,y = issued.details(*args)
                ms = (perf_counter_ns()-start)*1.e-6
                gap = abs(z-decision[i,j])
                bound = max(abs(x-ctrl["anchor"][i,j]),abs(y-ctrl["full"][i,j]))
                if not np.isfinite([gap,bound]).all() or gap>bound+1.e-9:
                    raise ArithmeticError("Single-record rule amplified an input discrepancy")
                rows.append((ms,gap,bound,abs(y-ctrl["full"][i,j])))
            times,error,limit,old = np.array(rows).T
            summary.append(dict(catalogue=tag,stage=stage,fold=k,seconds=d,n=len(ix),
                   median_ms=np.median(times),max_ms=times.max(),max_delta=error.max(),
                   old_max=old.max(),max_bound=limit.max(),excess=(error-limit).max()))
        print(tag,stage,k,"station check",flush=True)
    pd.DataFrame(summary).to_csv(dest/f"{tag}_station.csv",index=False,float_format="%.16g")


def run(a):
    root,tag,stage = a.root,a.tag,a.stage
    folder,dest = root/tag/("deadline_"+stage),a.dest/stage
    folder.mkdir(parents=True,exist_ok=True)
    ctx,refs,ctrl = endpoints(root,tag,stage)
    if a.mode!="replay":
        decision = fit_all(a,ctx,refs,ctrl,folder,dest)
    else:
        with np.load(folder/"predictions.npz") as z:
            np.testing.assert_array_equal(z["mix"],refs["mix"])
            decision = z["P82"]
    if a.mode!="fit":
        replay(a,ctx,ctrl,folder,dest,decision)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--original",type=Path,default=Path("results"))
    p.add_argument("--dest",type=Path,default=Path("results/deadline"))
    p.add_argument("--stage",choices=STAGES,required=True)
    p.add_argument("--weights",type=Path,default=os.getenv("EEW_WEIGHTS","checkpoints_backup"))
    p.add_argument("--samples",type=int,default=16)
    p.add_argument("--mode",choices=("fit","replay","both"),default="both")
    opt = p.parse_args()
    if opt.samples<1:
        p.error("Positive sample required")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for opt.tag in opt.tags:
            run(opt)
