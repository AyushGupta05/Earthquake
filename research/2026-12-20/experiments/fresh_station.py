"""P67. Standalone CPU use of a trained fold, followed by selected single-record checks."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import Compact
from experiments.connectivity import Support,policy
from experiments.fresh_fit import read,write
from experiments.fresh_score import check,masses
from experiments.fresh_split import BUDGETS,prepare
from experiments.local_fit import build
from experiments.peer import motion
from experiments.replay import DURATIONS,THRESHOLDS,median,pmf
from experiments.replay_identity import file_id
from experiments.screen import HEADS
from experiments.spectral import descriptors
from experiments.station import check_input
from experiments.station_example import examples
from experiments.station_export import raw_features
from experiments.station_policy import site_name
from experiments.weak_motion import describe


def export(cache,tag,scale,uid,role,features):
    """Requires training IDs here only. No calibration or test rows enter normalization."""
    k = role.testfold
    base = cache/f"fold{k}"
    cfg = read(cache/"run.json")
    budget = BUDGETS[scale]
    _,weights = masses(base,uid,budget,role,False)
    local = features[role.train]
    mean = local.mean(0)
    std = local.std(0).clamp_min(.001)
    rule = base/"compact.json.gz"
    with gzip.open(rule,"rt") as f:
        data = json.load(f)
    if (data["catalogue"]!=tag or data["fold"]!=k or data["protocol"]!=67
            or not 0.<=data["connectivity"]<=1. or data["station_width"]!=len(mean)):
        raise ValueError("Incompatible single-record decision")
    header = dict(catalogue=tag,fold=k,scale=scale,version=1,study=cfg["base_files"],
                  run=uid,mean=mean.tolist(),std=std.tolist(),distance=cfg["distance"],
                  c=data["connectivity"],rule=file_id(rule),
                  weights={f"{q['head']}_{q['seed']}.pt":q["sha256"] for q in weights})
    write(base/"station.json",header)


class FreshStation:
    """Loads only station.json, compact.json.gz and the primary states for one fold."""
    def __init__(self,study,folder,tag,scale,fold):
        cfg = read(folder/"station.json")
        if (cfg["catalogue"]!=tag or cfg["scale"]!=scale or cfg["fold"]!=fold
                or cfg["version"]!=1 or not 0.<=cfg["c"]<=1.
                or file_id(folder/"compact.json.gz")!=cfg["rule"]):
            raise ValueError("Inconsistent station setup")
        study = study.resolve()
        for script in ("common.py","models.py","../train_std_full.npy"):
            if file_id(study/script)!=cfg["study"][script]:
                raise ValueError("Training and inference code disagree")
        sys.path.insert(0,str(study))
        os.environ["TAILWORK_MAXLOGR"] = cfg["distance"]
        os.environ["TAILWORK_MAXMAG"] = "9.5"
        import common
        import models
        if (Path(common.__file__).resolve()!=study/"common.py"
                or Path(models.__file__).resolve()!=study/"models.py"
                or abs(float(models.R_CENTERS[-1])-float(cfg["distance"]))>1.e-5):
            raise RuntimeError("Start a new process for this model grid")
        self.rule = Compact(folder/"compact.json.gz",tag,fold)
        self.c = Support(cfg["c"],cfg["c"],{})
        self.mean,self.std = [torch.tensor(cfg[k],dtype=torch.float32) for k in ("mean","std")]
        if (self.mean.shape!=(self.rule.width,) or self.std.shape!=self.mean.shape
                or not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all()
                or torch.any(self.std<=0.)):
            raise ValueError("Wrong station normalization")
        self.amplitude = common.amplitude_features
        self.edges = torch.arange(-5,97,dtype=torch.float32)/10.-.05
        self.bank = {}
        spec = BUDGETS[scale]
        for head in HEADS:
            self.bank[head] = []
            for seed in spec.seeds:
                name = f"{head}_{seed}.pt"
                if file_id(folder/name)!=cfg["weights"][name]:
                    raise ValueError("Wrong primary checkpoint")
                net = build(head,len(self.mean),spec.width)
                net.load_state_dict(torch.load(folder/name,weights_only=True,map_location="cpu"))
                self.bank[head].append(net.eval())

    @torch.inference_mode()
    def forecast(self,wave,factors,station,seconds,accelerometer,site=None):
        if not isinstance(accelerometer,(bool,np.bool_)):
            raise ValueError("Supply the sensor type")
        x,f,s = check_input(wave,factors,station,len(self.mean),seconds)
        z = ((s-self.mean)/self.std).clamp(-10.,10.)[None]
        phys = (x-x.mean(-1,keepdim=True))*f[:,None]
        inputs = self.amplitude(phys[None])
        d = torch.tensor([DURATIONS.index(seconds)],dtype=torch.long)
        heads = {}
        for name,nets in self.bank.items():
            a = [pmf([m],*inputs,z,d,self.edges).numpy() for m in nets]
            heads[name] = np.mean(a,axis=0,dtype=np.float32)
        pulse = x.numpy()[None].astype(float)*f.numpy()[None,:,None]
        spec = descriptors(pulse,seconds).astype("f4")
        u = describe(pulse,np.array([accelerometer])).astype("f4")
        place = "" if site is None else site_name(*site)
        decisions = self.rule.correct(heads,seconds,s.numpy()[None],spec,u,[place],True)
        move = self.rule.epochs[seconds].moves.get(place,0.)
        r = median(heads["mix"]).astype(float)
        combined = policy(decisions["P58_anchor"],decisions["P58_tilt"],self.rule.g,
                        [move],[place],{1.:self.c},r,THRESHOLDS[self.rule.tag],False)
        return dict(mix=float(r[0]),P58=float(decisions["P58"][0]),P66=float(combined["P66"][0]))


def validate(a):
    tag,scale = a.tag,a.scale
    src = a.root/tag
    cache = a.out/scale/tag
    roles,_,_ = prepare(a.root,tag,scale)
    uid = check(cache,tag,scale,roles,src)
    raw = raw_features(src)
    fold,one = examples(tag,a.study,a.root)
    _,acc = motion(src,len(fold))
    with np.load(src/"meta.npz") as z:
        site,family = z["station"],z["family"]
    stage = "primary" if a.primary_only else "matched"
    with np.load(cache/("forecasts_"+stage+".npz")) as z:
        targets = {key:z[key] for key in ("mix","P58","P66")}
    logs = []
    for role in roles:
        k = role.testfold
        export(cache,tag,scale,uid,role,raw)
        start = perf_counter_ns()
        op = FreshStation(a.study,cache/f"fold{k}",tag,scale,k)
        load_ms = (perf_counter_ns()-start)*1.e-6
        ix = np.random.default_rng(20167+k).choice(role.test,a.samples,replace=False)
        if (fold[ix]!=k).any():
            raise ValueError("Forecasting with incorrect outer model")
        def record(i):
            return (*one(i,d),acc[i],(site[i],family[i]))
        for j,d in enumerate(DURATIONS):
            op.forecast(*record(ix[0]))
            for i in ix:
                fields = record(i)
                start = perf_counter_ns()
                here = op.forecast(*fields)
                ms = (perf_counter_ns()-start)*1.e-6
                errors = {key:abs(here[key]-v[i,j]) for key,v in targets.items()}
                if not np.isfinite(list(errors.values())).all():
                    raise ArithmeticError("Single-station replay failed")
                logs.append(dict(catalogue=tag,scale=scale,fold=k,seconds=d,load_ms=load_ms,
                                 elapsed_ms=ms,**errors))
    table = pd.DataFrame(logs)
    print(table.groupby("seconds").agg(typical_ms=("elapsed_ms","median"),
           max_free=("mix","max"),max_compact=("P58","max"),max_graph=("P66","max")))
    if scale!="smoke":
        directory = a.dest/scale/stage
        directory.mkdir(parents=True,exist_ok=True)
        table.to_csv(directory/f"{tag}_station.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("tag",choices=tuple(THRESHOLDS))
    p.add_argument("--scale",choices=tuple(BUDGETS),required=True)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--out",type=Path,default=Path(".cache/fresh"))
    p.add_argument("--dest",type=Path,default=Path("results/fresh"))
    p.add_argument("--samples",type=int,default=16)
    p.add_argument("--primary-only",action="store_true")
    args = p.parse_args()
    if args.samples<1:
        p.error("Use at least one sample")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        validate(args)
