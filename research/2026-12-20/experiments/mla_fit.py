"""P140. Full P67 bank with fit/calibration/forecast separation for MLAAPDE."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.fresh_fit import Batches, ensemble, pin, read, token
from experiments.fresh_split import BUDGETS, Assignment
from experiments.knet_fit import blocks, configure
from experiments.local_fit import Data, implementation
from experiments.mla_data import verified, ROOT, PUBLIC
from experiments.replay import DURATIONS
from experiments.replay_identity import file_id
from experiments.screen import HEADS
from experiments.training_panel import stratify

TAG, T, SPLIT = "mlaapde", 6, "time"
BUDGET = BUDGETS["full"]


def disjoint(v, tr, cal, test):
    parts = [np.unique(v[s]) for s in (tr,cal,test)]
    if sum(map(len,parts))!=len(np.unique(np.concatenate(parts))):
        raise ValueError("An event or sequence spans roles")


def roles(meta):
    y, period, month = meta["mag"],meta["period"],meta["month"]
    if not (np.isfinite(y).all() and np.isin(period,[-1,0,1,2,3]).all()
            and len(y)==len(period)==len(month)):
        raise ValueError("Invalid task labels")
    tr, cal, primary, extra = [np.flatnonzero(period==k) for k in range(4)]
    test = np.r_[primary,extra]
    expanded = np.flatnonzero(meta["enlarged"])
    if (min(len(tr),len(cal),len(primary),len(expanded))<2 or
            not np.array_equal(test,np.flatnonzero(period>=2)) or
            not np.all((month[tr]>=201901)&(month[tr]<=202012)) or
            not np.all((month[cal]>=202101)&(month[cal]<=202106)) or
            not np.all((month[test]>=202107)&(month[test]<=202204)) or
            not np.isin(expanded,test).all() or not np.isin(extra,expanded).all()):
        raise ValueError("Inconsistent chronological roles")
    ix,w = stratify(cal,y[cal],T,BUDGET.panel,96200)
    if not np.array_equal(ix,cal) or not np.all(w==1.):
        raise ValueError("Use the entire retained decision panel")
    disjoint(meta["cluster"],tr,cal,primary)
    disjoint(meta["event"],tr,cal,test)
    used = np.unique(meta["expanded"][np.r_[tr,cal]])
    if np.isin(meta["expanded"][expanded],used).any():
        raise ValueError("Enlarged test group links to fitting")
    return Assignment(0,1,tr,ix,w,test,len(cal),len(tr))


def load(folder,pins=PUBLIC):
    source = verified(folder,pins)
    with np.load(folder/"meta.npz") as z:
        meta = dict(z)
    return source, meta, roles(meta)


class Inputs(Data):
    """Recompute the amplitude features on each separately resampled prefix."""
    def __init__(self,folder,meta,device):
        from common import amplitude_features
        from models import distance_bin
        self.device = device
        self.y = torch.tensor(meta["mag"],device=device,dtype=torch.float32)
        self.n = len(self.y)
        self.st = torch.tensor(meta["static"],dtype=torch.float32)
        self.valid = torch.ones(self.n,device=device,dtype=torch.bool)
        self.rb = distance_bin(torch.tensor(meta["hyp_km"])).to(device)
        self.inputs = []
        for sec in DURATIONS:
            x = np.load(folder/("prefix%d.npy"%sec),mmap_mode="r")
            if x.shape!=(self.n,3,100*sec) or x.dtype!=np.float32:
                raise ValueError("Incorrect deadline inputs")
            parts = [blocks(x[i:i+4096],sec,amplitude_features) for i in range(0,self.n,4096)]
            self.inputs.append([torch.cat(a,0).to(device) for a in zip(*parts,strict=True)])


def manifest(source,role,study,device):
    names = ("mla_fit.py","mla_data.py","mla_windows.py","knet_fit.py","local_fit.py",
             "fresh_fit.py","fresh_split.py","bin_repair.py","training_panel.py",
             "screen.py","replay.py","event_matches.py")
    if source["grouping"]!=file_id(study/"prep_data.py"):
        raise ValueError("Grouping code changed")
    return dict(protocol=140,tag=TAG,threshold=T,split=SPLIT,budget=asdict(BUDGET),
                source=source,assignment=[role.describe()],device=str(device),
                implementation=implementation(device),heads=list(HEADS),
                code={name:file_id(Path(__file__).with_name(name)) for name in names},
                base={name:file_id(study/name) for name in
                      ("common.py","models.py","../train_std_full.npy")})


def check(root,study,pins=PUBLIC):
    source,meta,role = load(root/"data",pins)
    cfg = read(root/SPLIT/"run.json")
    uid = token(manifest(source,role,study,cfg["device"]))
    if uid!=token(cfg):
        raise ValueError("Input, preprocessing or training changed")
    return uid,meta,role


def run(root,study,device,pins=PUBLIC):
    configure(study)
    source,meta,role = load(root/"data",pins)
    owner = Inputs(root/"data",meta,device)
    data = Batches(owner,device)
    uid = pin(root/SPLIT,manifest(source,role,study,device))
    print(SPLIT,uid,flush=True)
    folder = root/SPLIT/"fold0"
    folder.mkdir(exist_ok=True)
    sta = owner.station(role.train)
    for label in (*HEADS,"free15"):
        ensemble(folder,uid,data,sta,role,BUDGET,label)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study",type=Path)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--pins",type=Path,default=PUBLIC)
    p.add_argument("--device",choices=("cpu","mps","cuda"),default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(a.root,a.study,a.device,a.pins)
