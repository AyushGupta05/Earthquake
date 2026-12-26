"""P79. Fit on the previous calibration panel and replay frozen one-deadline predictions."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import Compact,filename,keys
from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.decision import CUTOFF
from experiments.peer import motion
from experiments.progress_audit import endpoints,score
from experiments.progress_rule import forecast
from experiments.proximal import Potential
from experiments.prox_risk import experiment
from experiments.replay import DURATIONS,THRESHOLDS
from experiments.replay_identity import file_id
from experiments.time_audit import assignments,bank_data,triplet,STAGES
from experiments.triplet import Three


def predictor(root,rules,tag,stage,k):
    scale = stage.removeprefix("three-")
    scale = "archive" if scale=="prefix" else scale
    if stage.startswith("three-"):
        p = root/"three"/scale/tag/f"fold{k}"/"policy_012.json.gz"
        with gzip.open(p,"rt") as f:
            policy = Three.restore(json.load(f),tag,k,"012",True)
    else:
        p = (filename(rules,tag,k) if scale=="archive" else
             root/"fresh"/scale/tag/f"fold{k}"/"compact.json.gz")
        policy = Compact(p,tag,k,True)
    return policy,file_id(p)


def calibrated(root,rules,tag,stage,ctx,refs,with_held_expert=False):
    three = stage.startswith("three-")
    scale = stage.removeprefix("three-")
    scale = "archive" if scale=="prefix" else scale
    src = tag.split("_")[0]
    spec,station = study_sample(tag,root,ctx)
    u,_ = motion(root/src,len(station))
    with np.load(root/src/"meta.npz") as z:
        places = keys(z["station"],z["family"])
    roles,uid = assignments(root,tag,ctx,CUTOFF[tag],scale)
    for role in roles:
        ix,te,k = role.panel,role.test,role.testfold
        if (np.intersect1d(ctx["seq"][ix],ctx["seq"][te]).size
                or np.any(ctx["fold"][te]!=k) or len(np.unique(te))!=len(te)):
            raise ValueError("Invalid calibration panel or sequence leakage")
        if three:
            training,held = triplet(root,tag,scale,role)
        else:
            training,held = bank_data(root,tag,role,scale,refs["mix"],refs["eqdgr"],uid)
        policy,digest = predictor(root,rules,tag,stage,k)
        p,_,r,expert = training
        # In the three-network control, refs["eqdgr"] is a separate three-seed
        # competitor. Use the designated specialist alone on both sides of the split.
        test_expert = held[2]
        if test_expert.shape!=(len(te),3) or not np.isfinite(test_expert).all():
            raise ValueError("Missing test specialist")
        if not three:
            np.testing.assert_array_equal(test_expert,refs["eqdgr"][te])
        del held
        for j,d in enumerate(DURATIONS):
            a = policy.epochs[d].estimate(p[:,j],r[:,j],station[ix],spec[ix,j],
                                          u[ix,j],places[ix],policy.g,True)
            panel = (a["P58_anchor"],a["P58_tilt"],expert[:,j])
            if with_held_expert:
                panel += (test_expert[:,j],)
            yield role,j,d,policy.g,digest,panel
        del training,p,r,expert


def run(root,rules,dest,tag,stage):
    ctx,refs,bank = endpoints(root,tag,stage)
    t = CUTOFF[tag]
    out,design = {},[]
    folder = root/tag/("potential_"+stage)
    folder.mkdir(parents=True,exist_ok=True)
    counts = np.zeros((len(ctx["y"]),3),np.int8)
    prior_all = np.full_like(refs["mix"],np.nan,dtype=float)
    for role,j,d,g,digest,cal in calibrated(root,rules,tag,stage,ctx,refs,True):
        ix,te,k = role.panel,role.test,role.testfold
        test = bank["anchor"][te,j],bank["tilt"][te,j],cal[3]
        a,b,_ = test
        np.testing.assert_allclose(a+g*(b-a),bank["full"][te,j],atol=1.e-9,rtol=0.)
        prior_all[te,j] = forecast(a,bank["full"][te,j],d)
        values,model,stats = experiment(*cal[:3],ctx["y"][ix],role.weights,ctx["seq"][ix],t,
                                        g,g*np.sqrt(d/5.),test)
        for name,value in values.items():
            if name not in out:
                out[name] = np.full_like(prior_all,np.nan)
            out[name][te,j] = value
        counts[te,j] += 1
        info = dict(catalogue=tag,stage=stage,fold=k,seconds=d,protocol=79,original=digest)
        p = folder/f"f{k}_{d}.json"
        p.write_text(json.dumps(dict(**info,rule=model.export()),separators=(",",":"),allow_nan=False))
        saved = Potential.restore(json.loads(p.read_text())["rule"])
        np.testing.assert_array_equal(saved.predict(a,b),values["P79"])
        design.append(dict(**info,**stats,sha256=file_id(p),
                   disputed=int(np.sum(abs(values["greatest"]-values["least"])>1.e-9)),
                   test=len(te)))
        print(tag,stage,k,d,stats["eta"],stats["beta"],flush=True)
    if not (counts==1).all():
        raise ValueError("Incomplete outer folds")
    refs.update(P78=prior_all,conservative=bank["anchor"])
    save(folder,"predictions",mix=refs["mix"],P78=prior_all,**out)
    score(tag,stage,ctx,refs,out,dest/stage,("P79",))
    pd.DataFrame(design).to_csv(dest/stage/f"{tag}_design.csv",index=False,float_format="%.16g")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--rules",type=Path,default=Path("results"))
    p.add_argument("--dest",type=Path,default=Path("results/potential"))
    p.add_argument("--stage",choices=STAGES,required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(a.root,a.rules,a.dest,tag,a.stage)
