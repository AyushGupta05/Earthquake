"""P58. Fit and serve a single scalar correction. No archived decisions or C++ needed.

The three deadline fits share one training-only weight. At inference only one
prefix and static station metadata are required.
"""
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.decision import CUTOFF, _check
from experiments.landmark import grid, inner
from experiments.lattice_rule import RATIOS
from experiments.local_direction import Rule, fit as fit_direction, summaries, snap
from experiments.ordered_pool import choose, readout
from experiments.probe import design, warp
from experiments.projection import UniformBins
from experiments.replay import DURATIONS, median
from experiments.screen import HEADS
from experiments.site_diffusion import reversible, mapping
from experiments.spectral import descriptors, NAMES as SPECTRAL
from experiments.station_policy import site_name
from experiments.station_trees import Forest, pack
from experiments.useful_vote import movement, share
from experiments.weak_motion import describe, NAMES as MOTION


def costs(law,t,y,w,actions):
    """Mean and high-label losses relative to issuing T, for each column.

    The design distribution is half observed and half posterior. Within
    the posterior the two histograms have already been evenly pooled.
    """
    y,w = map(law.vector,(y,w))
    a = np.asarray(actions,float)
    if (a.ndim!=2 or a.shape[0]!=law.n or not a.size or not np.isfinite(a).all()
            or np.any(w<=0.) or not np.isfinite(w.sum()) or not np.isfinite(t)):
        raise ValueError("Invalid calibration actions")
    w = w/w.sum()
    high = y>=t
    ft,it = law.prob(t).clip(0.,1.),law.integral(t)
    pi = .5*np.dot(w,high+(1.-ft))
    if not pi>0.:
        raise ValueError("No design weight above the cutoff")
    def column(q):
        delta = q-t
        post = 2.*(law.integral(q)-it)-delta
        upper = np.where(q<t,-(1.-ft)*delta,post-ft*delta)
        atom = abs(q-y)-abs(t-y)
        return [.5*np.dot(w,atom+post),(.5/pi)*np.dot(w,high*atom+upper)]
    return np.array([column(q) for q in a.T]).T


def select(law,h,r,t,y,w):
    x = np.column_stack((r,grid(h,t)))
    c = costs(law,t,y,w,x)
    return choose(c,c[:,0],True)


def keys(station,family):
    if len(station)!=len(family):
        raise ValueError("Expected one sensor family per site")
    return np.array([site_name(a,b) for a,b in zip(station,family)])


def fit_epoch(t,p,r,y,w,seq,event,sites,station,spec,u):
    # The archive stores the specialist panel at single precision. Keep
    # float64 for the conservative endpoint and for all decisions at test.
    f = UniformBins(p.astype("f4"))
    x = design(f,r,t,spec,station)
    probe,_,held = inner(f,r,t,x,y,w,seq)
    law = UniformBins(.5*(f.p+held.p))
    choice = select(law,held,r,t,y,w)
    simple = select(f,f,r,t,y,w)
    basis = summaries(p,r.astype(float),t,station,spec,u)
    # The "three" training mode fits just the sensor view. The basis here
    # is constructed from the five-head pool, not from the free model.
    directions,_ = fit_direction(basis,y,w,"three")
    rule = directions.rules["P37_three"]
    ids,inv = np.unique(sites,return_inverse=True)
    transport = reversible(event,basis.p,w/w.mean())
    offsets = mapping(inv,w,transport).offset
    return dict(probe=pack(probe.tree),choice=choice,unwarped=simple,
                loc=rule.loc,scale=rule.scale,weights=rule.weights,
                grid=directions.rounding,sites=ids,moves=offsets),basis.p


def train(tag,fold,heads,y,w,seq,event,sites,station,spec,u):
    """Inputs are restricted to one outer training panel. No test examples."""
    if tag not in CUTOFF or fold not in range(5) or set(heads)!=set(HEADS):
        raise ValueError("Unknown fold, dataset or head")
    t = CUTOFF[tag]
    y,w = np.asarray(y,float),np.asarray(w,float)
    n = len(y)
    if (not n or any(np.shape(x)!=(n,) for x in (y,w,seq,event,sites))
            or not np.isfinite([y,w]).all() or (w<=0.).any()
            or any(heads[h].shape!=(n,len(DURATIONS),101) for h in HEADS)
            or station.ndim!=2 or len(station)!=n
            or spec.shape!=(n,len(DURATIONS),len(SPECTRAL))
            or u.shape!=(n,len(DURATIONS),len(MOTION))):
        raise ValueError("Training panel fields must match")
    block = {}
    medians = []
    for j,d in enumerate(DURATIONS):
        raw = _check({k:heads[k][:,j] for k in HEADS},HEADS)
        p = np.mean(list(raw.values()),axis=0,dtype=float)
        r = median(raw["mix"])
        block[str(d)],mu = fit_epoch(t,p,r,y,w,seq,event,sites,station,spec[:,j],u[:,j])
        medians.append(mu)
    good,length = movement(y,w,np.column_stack(medians),median(heads["eqdgr"]),t)
    return dict(version="compact1",catalogue=tag,fold=fold,t=t,levels=RATIOS,
                heads=HEADS,spectrum=SPECTRAL,motion=MOTION,station_width=station.shape[1],
                seconds=block,g=float(share(good.sum(),length.sum())))


def filename(dest,tag,k):
    return Path(dest)/f"compact_{tag}_fold{k}.json.gz"


def write(file,meta):
    def encode(v):
        if isinstance(v,(np.ndarray,np.generic)):
            return v.tolist()
        raise TypeError(type(v))
    body = json.dumps(meta,allow_nan=False,separators=(",",":"),default=encode).encode()
    tmp = file.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(body,compresslevel=5,mtime=0))
    tmp.replace(file)


def decision(x,r,t,choice):
    """Interpolate two candidate medians. Zero and minus one both denote r."""
    i,j,q = choice
    if (not all(isinstance(k,(int,np.integer)) and -1<=k<=len(RATIOS) for k in (i,j))
            or not 0.<=q<=1.):
        raise ValueError("Bad median selection")
    return readout(np.column_stack((r,grid(x,t))),r,choice)


def preserve(q,r,levels):
    for t in levels:
        q = np.where(r<t,np.minimum(q,np.nextafter(float(t),-np.inf)),np.maximum(q,t))
    return q


class Epoch:
    def __init__(self,t,meta,accelerate=False):
        self.t = t
        self.tree = Forest(meta["probe"],accelerate) if meta["probe"] is not None else None
        self.choice = meta["choice"]
        self.simple = meta["unwarped"]
        self.rule = Rule("sensor",*(np.asarray(meta[k],float) for k in ("loc","scale","weights")),t)
        self.grid = meta["grid"]
        self.moves = dict(zip(meta["sites"],meta["moves"]))
        if (len(self.moves)!=len(meta["sites"]) or len(self.moves)!=len(meta["moves"])
                or not np.isfinite(meta["moves"]).all() or self.grid not in (0.,10.,100.,1000.)):
            raise ValueError("Inconsistent station correction")

    def estimate(self,p,r,station,spec,u,sites,g,controls=False):
        r = np.asarray(r,float)
        f = UniformBins(p)
        t = self.t
        if (p.shape!=(len(r),101) or r.shape!=(f.n,) or len(station)!=f.n
                or u.shape!=(f.n,len(MOTION)) or spec.shape!=(f.n,len(SPECTRAL))
                or (sites is not None and len(sites)!=f.n)):
            raise ValueError("Input records must align")
        z = summaries(p,r,t,station,spec,u)
        step = self.rule.predict(z)-z.p
        off = 0. if sites is None else np.array([self.moves.get(k,0.) for k in sites])
        anchor = snap(z.p+.25*step+.25*off,self.grid)
        x = design(f,r,t,spec,station)["P15"]
        change = 0. if self.tree is None else .5*self.tree.predict(x).clip(-1.,1.)
        v = decision(warp(f,change),r,t,self.choice)
        q = anchor+g*(v-anchor)
        if not np.isfinite(q).all():
            raise ArithmeticError("Incomplete forecast")
        out = dict(P58=q)
        if controls:
            simple = decision(f,r,t,self.simple)
            out.update(P58_anchor=anchor,P58_tilt=v,P58_unwarped=anchor+g*(simple-anchor),
                       P58_half=anchor+.5*(v-anchor),P58_cap=np.minimum(q,np.maximum(t,r)),
                       P58_alarm=preserve(q,r,[t]),P58_fixed=preserve(q,r,[3.95,4.,t-.05,t]))
        return out


class Compact:
    def __init__(self,path,tag,fold,accelerate=False):
        with gzip.open(path,"rt",encoding="utf-8") as f:
            meta = json.load(f)
        if (tag not in CUTOFF or fold not in range(5) or meta["version"]!="compact1"
                or meta["catalogue"]!=tag or meta["fold"]!=fold or meta["t"]!=CUTOFF[tag]
                or tuple(meta["heads"])!=tuple(HEADS) or tuple(meta["spectrum"])!=SPECTRAL
                or tuple(meta["motion"])!=MOTION or not np.array_equal(meta["levels"],RATIOS)
                or not 0.<=meta["g"]<=1.):
            raise ValueError("Inconsistent compact decision")
        self.tag,self.fold,self.width,self.g = tag,fold,meta["station_width"],meta["g"]
        self.epochs = {d:Epoch(meta["t"],meta["seconds"][str(d)],accelerate) for d in DURATIONS}

    def pooled(self,p,r,seconds,station,spec,u,sites=None,controls=False):
        if seconds not in self.epochs or station.shape!=(len(r),self.width):
            raise ValueError("Incorrect station data or deadline")
        return self.epochs[seconds].estimate(p,r,station,spec,u,sites,self.g,controls)

    def correct(self,masses,seconds,station,spec,u,sites=None,controls=False):
        raw = _check(masses,HEADS)
        p = np.mean(list(raw.values()),axis=0,dtype=float)
        return self.pooled(p,median(raw["mix"]),seconds,station,spec,u,sites,controls)

    def forecast(self,model,wave,factors,station,seconds,accelerometer,site=None):
        """Return one scalar for a real prefix and a previously fitted model."""
        if (model.rules.tag!=self.tag or model.rules.fold!=self.fold or
                not isinstance(accelerometer,(bool,np.bool_))):
            raise ValueError("Missing instrument flag or wrong base model")
        masses = model.masses(wave,factors,station,seconds)
        signal = np.asarray(wave,"f4").astype(float)*np.asarray(factors,"f4")[:,None]
        spec = descriptors(signal[None],seconds).astype("f4")
        u = describe(signal[None],np.array([accelerometer])).astype("f4")
        sites = None if site is None else [site_name(*site)]
        out = self.correct(masses,seconds,np.asarray(station,"f4")[None],spec,u,sites)
        return float(out["P58"][0])
