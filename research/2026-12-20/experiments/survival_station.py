"""P72 inference using the original anchor and a revised one-coordinate probe."""
import gzip
import json

import numpy as np
import torch

from experiments.local_direction import summaries,snap
from experiments.replay import DURATIONS,median,pmf
from experiments.screen import HEADS
from experiments.spectral import descriptors
from experiments.station import check_input
from experiments.station_policy import site_name
from experiments.survival_tree import EPS,Revision
from experiments.triplet import aggregate
from experiments.weak_motion import describe


def anchor(ep,p,r,station,spec,motion,places):
    z = summaries(p,r.astype(float),ep.t,station,spec,motion)
    step = ep.rule.predict(z)-z.p
    shift = np.array([ep.moves.get(key,0.) for key in places])
    return snap(z.p+.25*step+.25*shift,ep.grid)


@torch.inference_mode()
def single(model,wave,factors,sta,seconds,sensor,place,kind):
    if not isinstance(sensor,(bool,np.bool_)):
        raise ValueError("Sensor type missing")
    x,f,s = check_input(wave,factors,sta,len(model.mean),seconds)
    pulse = x.numpy()[None].astype(float)*f.numpy()[None,:,None]
    spec = descriptors(pulse,seconds).astype("f4")
    motion = describe(pulse,np.array([sensor])).astype("f4")
    site = [""] if place is None else [site_name(*place)]
    if kind=="archive":
        heads = model.masses(wave,factors,sta,seconds)
    else:
        z = ((s-model.mean)/model.std).clamp(-10.,10.)[None]
        inputs = model.amplitude(((x-x.mean(-1,keepdim=True))*f[:,None])[None])
        d = torch.tensor([DURATIONS.index(seconds)],dtype=torch.long)
        def histogram(net):
            return pmf([net],*inputs,z,d,model.edges).numpy()
        if kind=="three":
            pool,r,_ = aggregate(np.stack([histogram(net) for net in model.nets],axis=1))
        elif kind=="fresh":
            heads = {k:np.mean([histogram(net) for net in model.bank[k]],axis=0,dtype="f4")
                     for k in HEADS}
        else:
            raise ValueError("Unknown deployment path")
    if kind!="three":
        pool = np.mean([heads[k] for k in HEADS],axis=0,dtype=float)
        r = median(heads["mix"])
    return pool,r,s.numpy()[None],spec,motion,site


class Revised:
    """An inference wrapper for a single P69 Station, P67 FreshStation, or P58 pair."""
    def __init__(self,model,original,folder,tag,stage,k,kind,fast=False):
        self.model,self.base,self.kind = model,original,kind
        if (kind=="three" and (original is not model.policy or not stage.startswith("three-"))
              or kind=="fresh" and (original is not model.rule or stage not in ("pilot","full"))
              or kind=="archive" and ((model.rules.tag,model.rules.fold)!=(tag,k)
                  or (original.tag,original.fold)!=(tag,k) or stage not in ("prefix","archive"))
              or kind not in ("three","fresh","archive")):
            raise ValueError("Unexpected predictor")
        with gzip.open(folder/f"revised{k}.json.gz","rt") as f:
            data = json.load(f)
        if ((data["tag"],data["stage"],data["fold"],data["eps"],data["protocol"])
                !=(tag,stage,k,EPS,72) or original.tag!=tag or original.g!=data["g"]):
            raise ValueError("Incompatible P72 fit")
        self.epochs = {d:Revision(original.epochs[d],data["epochs"][str(d)],fast)
                       for d in DURATIONS}

    def details(self,args,modes=None):
        d = args[3]
        values = single(self.model,*args,self.kind)
        p,r,station,spec,_,_ = values
        u = anchor(self.base.epochs[d],*values)
        out,x,s = self.epochs[d].apply(p,r,station,spec,u,self.base.g,modes)
        return out,x,s,values

    def forecast(self,wave,factors,station,seconds,accelerometer,site=None):
        out,*_ = self.details((wave,factors,station,seconds,accelerometer,site),("P72",))
        return float(out["P72"][0])
