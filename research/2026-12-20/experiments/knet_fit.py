"""P130–131. Fit the locked full-size P67 banks on the Japanese split."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import os
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.fresh_fit import Batches, ensemble, pin, read, token
from experiments.fresh_split import BUDGETS, Assignment, assign
from experiments.knet_data import verified
from experiments.local_fit import Data, implementation
from experiments.replay import DURATIONS
from experiments.replay_identity import file_id
from experiments.screen import HEADS
from experiments.training_panel import stratify

BUDGET = BUDGETS["full"]
TAG = "knet"
T = 6
SPLITS = ("time", "rotate")
ROOT = Path(".cache/knet")


def roles(meta, split):
    """The observational units are station records. No sequence can span roles."""
    y, group = meta["mag"], meta["cluster"]
    if split == "rotate":
        result = [assign(meta["fold"], group, y, T, np.ones(len(y), bool), k, "full")
                  for k in range(5)]
    elif split == "time":
        tr, cal, test = (np.flatnonzero(meta["period"]==j) for j in range(3))
        if min(len(tr),len(cal),len(test)) < 2:
            raise ValueError("Empty role")
        if not (np.all(meta["year"][tr] <= 2002) and
                np.isin(meta["year"][cal], (2003,2004)).all() and
                np.isin(meta["year"][test], (2005,2006)).all()):
            raise ValueError("Wrong chronological partition")
        ix, w = stratify(cal,y[cal],T,BUDGET.panel,96200)
        # The sole time experiment is stored as fold0 for compatibility with P67.
        result = [Assignment(0,1,tr,ix,w,test,len(cal),len(tr))]
    else:
        raise ValueError("Unknown split")
    for a in result:
        for key in ("event","cluster"):
            g = meta[key]
            r = [np.unique(g[z]) for z in (a.train,a.panel,a.test)]
            if sum(map(len,r)) != len(np.unique(np.concatenate(r))):
                raise ValueError("Overlapping role")
    return result


def load(folder, split):
    source = verified(folder)
    with np.load(folder/"meta.npz") as z:
        meta = dict(z)
    return source, meta, roles(meta,split)


def configure(study):
    """Match the common and distance grids. Used in a fresh training process."""
    os.environ["TAILWORK_MAXLOGR"] = "3.0"
    os.environ["TAILWORK_MAXMAG"] = "9.5"
    sys.path.insert(0, str(study.resolve()))
    import common
    import models
    if (Path(common.__file__).resolve() != (study/"common.py").resolve() or
            Path(models.__file__).resolve() != (study/"models.py").resolve() or
            common.MAXMAG != 9.5 or abs(float(models.R_CENTERS[-1])-3.) > 1.e-5):
        raise ValueError("Start a new process with the original model definitions")


def blocks(raw, seconds, features):
    prefix = torch.tensor(raw[:,:,:100*seconds],dtype=torch.float32)
    return features(prefix-prefix.mean(-1, keepdim=True))


class Inputs(Data):
    """Use the original amplitude features, station normalization and batching."""
    def __init__(self, folder, meta, device):
        from common import amplitude_features
        from models import distance_bin
        self.device = device
        self.y = torch.tensor(meta["mag"], device=device, dtype=torch.float32)
        self.n = len(self.y)
        self.st = torch.tensor(meta["static"],dtype=torch.float32)
        self.valid = torch.ones(self.n, device=device, dtype=torch.bool)
        self.rb = distance_bin(torch.tensor(meta["hyp_km"])).to(device)
        raw = np.load(folder/"prefix.npy",mmap_mode="r")
        if raw.shape != (self.n,3,500) or raw.dtype != np.float32:
            raise ValueError("Unaligned waveform file")
        self.inputs = []
        for sec in DURATIONS:
            pieces = [blocks(raw[i:i+4096],sec,amplitude_features)
                      for i in range(0,self.n,4096)]
            self.inputs.append([torch.cat(bufs,0).to(device) for bufs in zip(*pieces)])


def manifest(source, assignments, split, study, device):
    names = ("knet_fit.py","knet_data.py","local_fit.py","fresh_fit.py","fresh_split.py",
             "bin_repair.py","training_panel.py","screen.py","replay.py")
    return dict(protocol=131,tag=TAG,threshold=T,split=split,budget=asdict(BUDGET),
                source=source, assignment=[r.describe() for r in assignments],
                device=str(device),implementation=implementation(device),heads=list(HEADS),
                code={name:file_id(Path(__file__).with_name(name)) for name in names},
                base={name:file_id(study/name) for name in
                      ("common.py","models.py","../train_std_full.npy")})


def check(root, study, split):
    source, meta, assignments = load(root/"data", split)
    cfg = read(root/split/"run.json")
    uid = token(manifest(source,assignments,split,study,cfg["device"]))
    if uid != token(cfg):
        raise ValueError("Input, preprocessing or training changed")
    return uid, meta, assignments


def run(root, study, split, device):
    configure(study)
    source, meta, assignments = load(root/"data",split)
    owner = Inputs(root/"data",meta,device)
    data = Batches(owner,device)
    uid = pin(root/split,manifest(source,assignments,split,study,device))
    print(split, uid, flush=True)
    for role in assignments:
        folder = root/split/f"fold{role.testfold}"
        folder.mkdir(exist_ok=True)
        sta = owner.station(role.train)
        for label in (*HEADS, "free15"):
            ensemble(folder,uid,data,sta,role,BUDGET,label)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("split",choices=SPLITS)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--device",choices=("cpu","mps","cuda"),default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(a.root,a.study,a.split,a.device)
