"""Research inference at a single station, for exactly one post-pick prefix.

A saved station_<catalogue>.json supplies the fold-specific decision parameters.
The inference path never opens the catalogue, outcomes, training panels or splits.
Use only trusted checkpoint and study directories, one model-grid version per process.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.decision import Decision,CUTOFF,_check
from experiments.guarded import Solution
from experiments.projection import UniformBins,preserve_alert,project
from experiments.quantile_budget import Policy
from experiments.quantile_rule import apply
from experiments.replay import DURATIONS,load_models,pmf
from experiments.screen import HEADS
from experiments.signs import SignFit


def table(pars):
    threshold=np.asarray(pars["threshold"],float)
    tie=np.asarray(pars["tie"],float)
    if threshold.shape!=(24,) or tie.shape!=threshold.shape:
        raise ValueError("Inconsistent 24-price table")
    return Policy(threshold,tie)


class Rules:
    """No waveform code needed for callers who already have the five valid PMFs."""
    def __init__(self,path,tag,fold):
        meta=json.loads(Path(path).read_text())
        if (meta["version"]!=1 or tag not in CUTOFF or fold not in range(5) or
                meta["catalogue"]!=tag or meta["threshold"]!=CUTOFF[tag]):
            raise ValueError("Decision version, catalogue, fold or cut mismatch")
        self.tag,self.fold,self.t=tag,fold,CUTOFF[tag]
        self.logr=meta["distance_maxlog"]
        self.checksums=meta["study"]
        self.data=meta["folds"][str(fold)]
        self.rules={}
        self.tables={}
        for sec in DURATIONS:
            entry=self.data["seconds"][str(sec)]
            config=entry["policy"]
            if config["threshold"]!=self.t:
                raise ValueError("Invalid decision threshold")
            sign=SignFit(**{k:np.array(v,float) for k,v in config["sign"].items()})
            self.rules[sec]=Decision(self.t,Solution(**config["guard"]),sign,config["anchor_price"])
            self.tables[sec]=(table(entry["P11"]),table(entry["P13"]) if entry["P13"] else None)

    def correct(self,masses,seconds):
        if seconds not in DURATIONS:
            raise ValueError("Unknown duration")
        p=_check(masses,HEADS)
        result=self.rules[seconds](p)
        r=result["mix"]
        f=UniformBins(np.mean(list(p.values()),axis=0,dtype=float))
        v=np.clip(1.-f.prob(self.t-.05),0.,1.)
        share=v/(v+self.data["train_prior"])
        result["P1"]=preserve_alert(r,project(f,r,self.t,share,.06).point)
        for method,rule in zip(("P11","P13"),self.tables[seconds]):
            value=apply(f,r,self.t,rule) if rule is not None else r.copy()
            if ((value<r).any() or
                    any(((value>=b)!=(r>=b)).any() for b in (3.95,self.t-.05,self.t))):
                raise ArithmeticError("Decision boundary crossed")
            result[method]=value
        if not all(np.isfinite(a).all() for a in result.values()):
            raise ValueError("Nonfinite prediction")
        return result


def check_input(wave,factors,station,n_static,seconds):
    if seconds not in DURATIONS:
        raise ValueError("A 1, 3 or 5 second prefix is required")
    x,f,s=[np.array(a,dtype=np.float32,copy=True,order="C") for a in (wave,factors,station)]
    if (x.shape!=(3,seconds*100) or f.shape!=(3,) or s.shape!=(n_static,)
            or not all(np.isfinite(a).all() for a in (x,f,s))):
        raise ValueError("Supply only one finite three-channel prefix, factors and station vector")
    return torch.from_numpy(x),torch.from_numpy(f),torch.from_numpy(s)


class Station:
    """Raw model-input waveform to point estimates, with models loaded once.

    wave has shape (3,100*seconds), in the data units and channel order of
    prefix_check.provider. factors convert each demeaned channel to physical
    units. station is the unnormalized vector with station coordinates when
    required. The fold is selected at model load, never inferred from a label.
    """
    def __init__(self,rules,study,weights,device="cpu"):
        self.rules=rules
        self.device=device
        study=Path(study).resolve()
        for name in ("common.py","models.py"):
            if sha256((study/name).read_bytes()).hexdigest()!=rules.checksums[name]:
                raise ValueError(f"Incompatible study file {name}")
        if sha256((study.parent/"train_std_full.npy").read_bytes()).hexdigest()!=rules.checksums["std"]:
            raise ValueError("Incompatible channel normalization")
        # In the historical module the distance bin limit is fixed at import time.
        os.environ["TAILWORK_MAXLOGR"]=rules.logr
        sys.path.insert(0,str(study))
        import common,models
        if (any(Path(lib.__file__).resolve().parent!=study for lib in (common,models)) or
                abs(float(models.R_CENTERS[-1])-float(rules.logr))>1.e-5):
            raise RuntimeError("Wrong model version, open a fresh process for this distance grid")
        self.features=common.amplitude_features
        self.mean=torch.tensor(rules.data["mean"],dtype=torch.float32)
        self.std=torch.tensor(rules.data["std"],dtype=torch.float32)
        if (self.std.shape!=self.mean.shape or self.std.ndim!=1 or not torch.isfinite(self.mean).all()
                or not torch.isfinite(self.std).all() or (self.std<=0.).any()):
            raise ValueError("Bad station normalization")
        self.local=rules.tag.endswith("_local")
        directory=Path(weights)/rules.tag
        self.nets={}
        for h in HEADS:
            if self.local:
                from experiments.local_fit import build,PRIMARY
                nets=[]
                for s in PRIMARY:
                    path=directory/h/f"f{rules.fold}_s{s}.pt"
                    net=build(h,len(self.mean),.5)
                    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"),strict=True)
                    nets.append(net.eval().to(device))
            else:
                nets=load_models(study,directory,h,len(self.mean),rules.fold,device)
            self.nets[h]=nets
        self.edges=torch.arange(-5,97,dtype=torch.float32,device=device)/10.-.05

    @torch.inference_mode()
    def masses(self,wave,factors,station,seconds,only_free=False):
        """Three-seed histograms. Optionally run only the reference mixture."""
        x,f,s=check_input(wave,factors,station,len(self.mean),seconds)
        sta=((s-self.mean)/self.std).clamp(-10.,10.)[None].to(self.device)
        physical=((x-x.mean(-1,keepdim=True))*f[:,None])[None]
        raw=physical if self.local else physical.to(self.device)
        z=tuple(v.to(self.device) for v in self.features(raw))
        d=torch.tensor([DURATIONS.index(seconds)],dtype=torch.long,device=self.device)
        p={}
        for name,nets in self.nets.items():
            if only_free and name!="mix":
                continue
            if self.local:
                # These training runs rounded each network before ensembling.
                v=[pmf([net],*z,sta,d,self.edges).cpu().numpy().astype("f2") for net in nets]
                p[name]=np.mean(v,axis=0,dtype=np.float32).astype("f2")
            else:
                p[name]=pmf(nets,*z,sta,d,self.edges).cpu().numpy().astype("f2")
        return p

    def forecast(self,wave,factors,station,seconds):
        p=self.masses(wave,factors,station,seconds)
        return {k:float(v[0]) for k,v in self.rules.correct(p,seconds).items()}
