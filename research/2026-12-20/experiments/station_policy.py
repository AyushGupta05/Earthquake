"""Evaluate learned decisions using only one station, its prior metadata and its prefix.

A bundle is a gzip-compressed numerical JSON file. No pickle or native helper
is required on the decision path. The CLI verifier enables optional native
acceleration for archived cohorts.
"""
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.coverage_tilt import tilted
from experiments.decision import CUTOFF,_check
from experiments.landmark import grid
from experiments.local_direction import Rule,summaries,snap
from experiments.ordered_pool import readout
from experiments.probe import design,warp
from experiments.projection import UniformBins,project
from experiments.quantile_budget import Policy
from experiments.quantile_rule import ceiling
from experiments.replay import DURATIONS,median
from experiments.resolution import adjust
from experiments.robust_gain import action
from experiments.screen import HEADS
from experiments.site_steps import steps
from experiments.spectral import descriptors,NAMES as SPECTRAL
from experiments.station_trees import Forest
from experiments.surplus_rule import bands
from experiments.uncross import Crossing
from experiments.weak_motion import describe,NAMES as MOTION


def filename(dest,tag,k):
    return Path(dest)/f"decisions_{tag}_fold{k}.json.gz"


def site_name(station,family):
    return str(int(station))+"/"+str(family)


def policy(meta):
    a,b=map(lambda k:np.asarray(meta[k],float),("threshold","tie"))
    if (a.ndim!=1 or a.shape!=b.shape or not np.isfinite([a,b]).all()
            or np.any((b<0.)|(b>1.))):
        raise ValueError("Invalid ordered score thresholds")
    return Policy(a,b)


class Local:
    def __init__(self,meta,t):
        self.rule=Rule("sensor",*(np.asarray(meta[key],float) for key in ("loc","scale","weights")),t)
        self.grid=meta["grid"]
        self.mean,self.high=meta["mean"],meta["high"]
        self.keys=list(meta["sites"])
        if len(self.keys)!=len(set(self.keys)):
            raise ValueError("Station codes must be unique")
        self.lookup={k:i for i,k in enumerate(self.keys)}
        self.moves=np.column_stack((meta["reversible"],meta["supervised"]))
        if self.moves.shape!=(len(self.keys),2) or not np.isfinite(self.moves).all():
            raise ValueError("Invalid station offsets")
        self.moves=np.vstack((self.moves,np.zeros((1,2))))

    def predict(self,basis,sites,three):
        prediction=self.rule.predict(basis)
        local=adjust(basis.p,prediction,self.grid,self.mean,self.high)
        if three:
            out={"P37_three":prediction,"P43_three_base":local["P42"]}
            prefix="P43_three"
        else:
            out={"P37_sensor":prediction,"P42":local["P42"]}
            prefix="P43"
        if sites is not None:
            if len(sites)!=len(basis.p):
                raise ValueError("Expect one station key per row")
            off=self.moves[[self.lookup.get(key,-1) for key in sites]]
            for label,d in (("",off[:,0]),("_label",off[:,1]),("_both",off.mean(1))):
                out[prefix+label]=snap(local["P42_continuous"]+.25*d,self.grid)
            out.update(steps(basis.p,prediction,self.grid,off[:,0],off[:,1],three))
        return out


class Epoch:
    def __init__(self,meta,t,accelerate=False):
        self.t,self.accelerate=t,accelerate
        self.probe=Forest(meta["probe"],accelerate) if meta["probe"] is not None else None
        self.trees=[Forest(spec,accelerate) for spec in meta["trees"]]
        self.nominal=policy(meta["teacher"])
        self.signed=policy(meta["signed"])
        self.tilt=np.asarray(meta["tilt"],float)
        self.linear=meta["linear"]
        self.weights=np.asarray(meta["weights"],float)
        self.edge=np.asarray(meta["edge"],float)
        self.gates={k:Crossing(t,np.asarray(v,float)) for k,v in meta["gates"].items()}
        self.select=meta["select"]
        self.pooled=Local(meta["pooled"],t)
        self.free=Local(meta["free"],t)
        if (len(self.trees)!=6 or self.weights.ndim!=2 or self.weights.shape[1]!=26
            or self.edge.shape!=(len(self.weights)+1,) or self.edge[0]!=0. or self.edge[-1]!=1.
            or (np.diff(self.edge)<0.).any() or not np.isfinite(self.weights).all()
            or not np.isfinite(self.edge).all() or self.weights.min()<-1.e-12
            or abs(self.weights.sum(1)-1.).max()>1.e-8):
            raise ValueError("Incomplete price path")

    def evaluate(self,mix,pooled,station,spec,motion,sites=None,menus=False):
        t=self.t
        r=median(mix).astype(float)
        points={"mix":r}
        if motion.shape!=(len(r),len(MOTION)) or spec.shape!=(len(r),len(SPECTRAL)):
            raise ValueError("Incompatible current-prefix summaries")
        def basis(x):
            return summaries(x,r,t,station,spec,motion)
        points.update(self.free.predict(basis(mix),sites,True))
        if pooled is None:
            if menus:
                raise ValueError("The price menu needs all head families")
            return points
        f=UniformBins(pooled)
        p=f.quantile(.5)
        points["pool"]=p
        points.update(self.pooled.predict(basis(pooled),sites,False))
        x=design(f,r,t,spec,station)["P15"]
        warp_fit=np.zeros(len(r)) if self.probe is None else .5*self.probe.predict(x).clip(-1.,1.)
        h=warp(f,warp_fit)
        z=bands(h,r,t,self.nominal)
        points["P15"]=z.template
        points["P18"]=z.pieces(4.).issue(self.signed)
        points["P19_min"]=project(tilted(h,self.tilt),r,ceiling(r,t),.5,.06).minimum
        raw=p[:,None]+np.column_stack([model.predict(x) for model in self.trees])
        raw=raw.clip(f.lower,f.lower+f.k*f.width)
        experts=np.column_stack((r,grid(h,t),raw))
        outputs={"raw":np.einsum("nk,dk->nd",experts,self.weights,optimize=False)}
        for name,gate in self.gates.items():
            outputs[name]=(gate.predict(outputs["raw"]) if self.accelerate
                           else gate.portable(outputs["raw"]))
        for key,(name,rule) in self.select.items():
            points[key]=readout(outputs[name],r,rule)
        augmented=np.column_stack((experts,p))
        for key,(mode,weights) in self.linear.items():
            points[key]=action(augmented,weights,t,mode)
        if not all(np.isfinite(v).all() for v in points.values()):
            raise ArithmeticError("Nonfinite decisions")
        if menus:
            return points,{"edge":self.edge.copy(),**outputs}
        return points


class FieldRules:
    def __init__(self,file,tag,fold,accelerate=False):
        with gzip.open(file,"rt",encoding="utf-8") as f:
            meta=json.load(f)
        if (meta["version"]!=1 or meta["catalogue"]!=tag or tag not in CUTOFF
            or fold not in range(5) or meta["fold"]!=fold or meta["t"]!=CUTOFF[tag]
            or tuple(meta["spectrum"])!=SPECTRAL or tuple(meta["motion"])!=MOTION
            or tuple(meta["heads"])!=tuple(HEADS)):
            raise ValueError("Incorrect decision bundle version or provenance")
        self.tag,self.fold,self.station_width=tag,fold,meta["station_width"]
        self.epochs={d:Epoch(meta["seconds"][str(d)],CUTOFF[tag],accelerate) for d in DURATIONS}

    def correct(self,masses,seconds,station,spec,motion,sites=None,menus=False):
        if seconds not in DURATIONS:
            raise ValueError("Unknown deadline")
        p=_check(masses,("mix",) if set(masses)=={"mix"} else HEADS)
        if station.shape!=(len(p["mix"]),self.station_width):
            raise ValueError("Unexpected static input")
        pool=np.mean(list(p.values()),axis=0,dtype=float) if len(p)>1 else None
        return self.epochs[seconds].evaluate(p["mix"],pool,station,spec,motion,sites,menus)

    def forecast(self,station_model,wave,factors,station,seconds,accelerometer,
                 site=None,only_free=False):
        """One prefix in the original channel order. Site is an optional (ID, family) pair."""
        if (station_model.rules.tag!=self.tag or station_model.rules.fold!=self.fold or
                not isinstance(accelerometer,(bool,np.bool_))):
            raise ValueError("Mismatched model or missing instrument type")
        masses=station_model.masses(wave,factors,station,seconds,only_free=only_free)
        signal=np.asarray(wave,"f4").astype(float)*np.asarray(factors,"f4")[:,None]
        spec=descriptors(signal[None],seconds).astype("f4")
        u=describe(signal[None],np.array([accelerometer])).astype("f4")
        codes=None if site is None else [site_name(*site)]
        points=self.correct(masses,seconds,np.asarray(station,"f4")[None],spec,u,codes)
        return {k:float(v[0]) for k,v in points.items()}
