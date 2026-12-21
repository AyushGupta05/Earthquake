"""P69 single-record path and P71 recovery of the primary free calibration scores."""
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

from experiments.cost_audit import save
from experiments.fresh_fit import artifact,read,write
from experiments.fresh_split import BUDGETS
from experiments.ledger import context
from experiments.local_fit import PRIMARY
from experiments.peer import motion
from experiments.prefix_check import provider
from experiments.replay import DURATIONS,THRESHOLDS,median,pmf
from experiments.replay_identity import file_id
from experiments.spectral import descriptors
from experiments.station import check_input
from experiments.station_example import examples
from experiments.station_export import raw_features
from experiments.station_policy import site_name
from experiments.triplet import ORDERS,Three,layout
from experiments.triplet_run import distance_grid,identity,verify
from experiments.weak_motion import describe


def states(a,role,uid):
    items = []
    for head,j in layout(ORDERS[0]):
        if a.scale=="archive":
            folder = Path(a.tag)/(head+"_nll"+("","_s2","_s3")[j])
            k = int(read(a.weights/folder/"record.json")["args"]["k"])
            rel = folder/f"fold{role.testfold}_model.pt"
            width,source = 1.,a.weights
        else:
            parent = Path(a.scale)/a.tag/f"fold{role.testfold}"
            artifact(a.fresh/parent,head,uid,len(role.output()),PRIMARY)
            rel = parent/f"{head}_{PRIMARY[j]}.pt"
            width,k,source = BUDGETS[a.scale].width,6,a.fresh
        items.append(dict(head=head,j=j,path=str(rel),sha256=file_id(source/rel),k=k,width=width))
    return items


def checkout(study,tag,scale,study_id):
    study = study.resolve()
    for key in ("common.py","models.py","../train_std_full.npy"):
        if file_id(study/key)!=study_id[key]:
            raise ValueError("Different model source files")
    sys.path.insert(0,str(study))
    grid = distance_grid(tag,scale)
    os.environ["TAILWORK_MAXMAG"],os.environ["TAILWORK_MAXLOGR"] = "9.5",grid
    import common
    import models
    if (Path(common.__file__).resolve()!=study/"common.py" or
           Path(models.__file__).resolve()!=study/"models.py" or abs(float(models.R_CENTERS[-1])-float(grid))>1.e-5):
        raise RuntimeError("Use a separate process for each model grid")
    return common.amplitude_features,models.MagnitudeModel


class Station:
    """Only three states, a fitted P69 policy and a fold-specific configuration."""
    def __init__(self,study,source,folder,tag,scale,k):
        cfg = read(folder/"three_station.json")
        rule = folder/f"policy_{ORDERS[0]}.json.gz"
        if ((cfg["version"],cfg["tag"],cfg["scale"],cfg["fold"])!=(1,tag,scale,k)
                or file_id(rule)!=cfg["policy"] or len(cfg["states"])!=3):
            raise ValueError("Incorrect three-network assignment")
        self.amplitude,model = checkout(study,tag,scale,cfg["study"])
        with gzip.open(rule,"rt") as f:
            self.policy = Three.restore(json.load(f),tag,k,ORDERS[0])
        self.mean,self.std = [torch.tensor(cfg[key],dtype=torch.float32) for key in ("mean","std")]
        if (self.mean.shape!=(self.policy.width,) or self.std.shape!=self.mean.shape
                or not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all()
                or torch.any(self.std<=0.)):
            raise ValueError("Incorrect station inputs")
        self.nets = []
        for state,(h,j) in zip(cfg["states"],layout(ORDERS[0])):
            path = source/state["path"]
            if (state["head"],state["j"],state["sha256"])!=(h,j,file_id(path)):
                raise ValueError("Checkpoint mismatch")
            net = model(h,len(self.mean),k=state["k"],width_mult=state["width"])
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
            self.nets.append(net.eval())
        self.edges = torch.arange(-5,97,dtype=torch.float32)/10.-.05

    @torch.inference_mode()
    def forecast(self,wave,factors,station,seconds,accelerometer,site=None):
        if not isinstance(accelerometer,(bool,np.bool_)):
            raise ValueError("Supply the sensor type")
        x,f,s = check_input(wave,factors,station,len(self.mean),seconds)
        z = ((s-self.mean)/self.std).clamp(-10.,10.)[None]
        phys = (x-x.mean(-1,keepdim=True))*f[:,None]
        inputs = self.amplitude(phys[None])
        d = torch.tensor([DURATIONS.index(seconds)],dtype=torch.long)
        bank = np.stack([pmf([m],*inputs,z,d,self.edges).numpy() for m in self.nets],axis=1)
        pulse = x.numpy()[None].astype(float)*f.numpy()[None,:,None]
        spec = descriptors(pulse,seconds).astype("f4")
        u = describe(pulse,np.array([accelerometer])).astype("f4")
        place = "" if site is None else site_name(*site)
        values = self.policy.correct(bank,seconds,s.numpy()[None],spec,u,[place])
        return {k:float(v[0]) for k,v in values.items()}


@torch.inference_mode()
def recover(op,role,a,raw,load,folder,factor,run):
    """Evaluate the single free member on the calibration panel with P69 numerics."""
    n = len(role.panel)
    x = np.empty((n,3,101),"f4")
    st = ((raw-op.mean)/op.std).clamp(-10.,10.)
    edges = torch.arange(-5,97,dtype=torch.float32,device=a.device)/10.-.05
    net = op.nets[0].to(a.device)
    for b in range(0,n,a.batch):
        ids = role.panel[b:b+a.batch]
        # Replicate a calibration row for the terminal batch. No test trajectories.
        count = min(a.batch,len(role.output())-b)
        ix = np.pad(ids,(0,count-len(ids)),mode="edge")
        z = st[ix].to(a.device)
        for j,d in enumerate(DURATIONS):
            wave = torch.from_numpy(load(ix,d)).float()
            signal = (wave-wave.mean(-1,keepdim=True))*factor[ix,:,None]
            if a.scale=="archive":
                signal = signal.to(a.device)
            channels = [v.to(a.device) for v in op.amplitude(signal)]
            secs = torch.full((len(ix),),j,dtype=torch.long,device=a.device)
            x[b:b+len(ids),j] = pmf([net],*channels,z,secs,edges).cpu().numpy()[:len(ids)]
    with np.load(folder/"members.npz") as z:
        np.testing.assert_array_equal(median(x),z["r"][:n])
    save(folder,"single_mix",run=run,fold=role.testfold,ix=role.panel,mass=x)
    return file_id(folder/"single_mix.npz")


def run(a):
    tag,scale = a.tag,a.scale
    base = a.root/tag
    dest = a.out/scale/tag
    cfg = read(dest/"run.json")
    a.batch,a.device = cfg["batch"],cfg["device"]
    roles,uid,run = identity(a,context(tag,a.root))
    checkout(a.study,tag,scale,cfg["network_files"])
    raw = raw_features(base)
    fold,one = examples(tag,a.study,a.root)
    load = provider(base,tag,a.study.resolve(),False)
    _,acc = motion(base,len(fold))
    with np.load(base/"meta.npz") as z:
        site,family = z["station"],z["family"]
        factor = torch.from_numpy(z["phys_factor"].astype("f4"))
    logs = []
    for role in roles:
        k = role.testfold
        folder = dest/f"fold{k}"
        verify(folder,run,k)
        x = raw[role.train]
        header = dict(version=1,tag=tag,fold=k,scale=scale,mean=x.mean(0).tolist(),
           std=x.std(0).clamp_min(.001).tolist(),states=states(a,role,uid),
           study=cfg["network_files"],policy=file_id(folder/f"policy_{ORDERS[0]}.json.gz"))
        write(folder/"three_station.json",header)
        source = a.weights if scale=="archive" else a.fresh
        start = perf_counter_ns()
        op = Station(a.study,source,folder,tag,scale,k)
        load_ms = (perf_counter_ns()-start)*1.e-6
        panel = np.random.default_rng(20169+k).choice(len(role.test),a.samples,replace=False)
        with np.load(folder/"test.npz") as z:
            targets = {key:z[key] for key in ("P69","pool","P69_graph")}
        for j,d in enumerate(DURATIONS):
            for pos in panel:
                i = role.test[pos]
                if fold[i]!=k:
                    raise ValueError("Wrong test fold")
                args = (*one(i,d),acc[i],(site[i],family[i]))
                start = perf_counter_ns()
                values = op.forecast(*args)
                ms = (perf_counter_ns()-start)*1.e-6
                delta = {key:abs(values[key]-v[pos,j]) for key,v in targets.items()}
                if not np.isfinite(list(delta.values())).all():
                    raise ArithmeticError("Invalid single-record prediction")
                logs.append(dict(tag=tag,scale=scale,fold=k,seconds=d,
                                 elapsed_ms=ms,load_ms=load_ms,**delta))
        if not a.station_only:
            digest = recover(op,role,a,raw,load,folder,factor,run)
            write(folder/"single_mix.json",dict(run=run,k=k,sha256=digest))
        print(tag,k,"checked",flush=True)
    table = pd.DataFrame(logs)
    print(table.groupby("seconds").agg(typical_ms=("elapsed_ms","median"),
          worst=("P69","max"),graph=("P69_graph","max"),pool=("pool","max")))
    out = a.dest/scale
    out.mkdir(parents=True,exist_ok=True)
    table.to_csv(out/f"{tag}_station.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("tag",choices=tuple(THRESHOLDS))
    p.add_argument("--scale",choices=("archive","pilot","full"),required=True)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--out",type=Path,default=Path(".cache/three"))
    p.add_argument("--fresh",type=Path,default=Path(".cache/fresh"))
    p.add_argument("--original",type=Path,default=Path("results"))
    p.add_argument("--dest",type=Path,default=Path("results/three"))
    p.add_argument("--weights",type=Path,default=os.getenv("EEW_WEIGHTS","checkpoints_backup"))
    p.add_argument("--samples",type=int,default=16)
    p.add_argument("--station-only",action="store_true")
    args = p.parse_args()
    if args.samples<1:
        p.error("Positive sample count required")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)
