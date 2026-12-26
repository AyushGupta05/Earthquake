"""Strict single-prefix summaries and log-spectrum shape contrasts for P15."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
from scipy.fft import rfft

from experiments.metrics import metadata
from experiments.prefix_check import provider
from experiments.replay import DURATIONS,THRESHOLDS


CORNERS=(.5,1.,2.,4.,8.,16.,32.)
RAW=("log_rms","log_crest","energy_center","energy_spread","late_over_early",
     "growth_20","growth_40","growth_60","growth_80","growth_100","log_rms_rate",
     "hertz","log_frequency","spectral_spread","log_slope","attenuation",
     "relative_below_2","relative_2_4","relative_4_8","relative_8_16","relative_16_32",
     "energy_entropy")
CONTRAST=tuple(f"corner_{i:g}" for i in CORNERS)+("unexplained","best_template","shape_gain")
NAMES=RAW+CONTRAST


@lru_cache
def projector(period):
    if period not in DURATIONS:
        raise ValueError("Invalid prefix duration")
    # DC excluded. Keep all strictly positive frequencies through 20 Hz.
    f=np.arange(1,20*period+1,dtype=float)/period
    nuisance=np.column_stack((np.ones(len(f)),np.log(f),f))
    dual=np.linalg.pinv(nuisance)
    residual=np.eye(len(f))-np.einsum("ij,jk->ik",nuisance,dual)
    raw=-np.log1p((f[None,:]/np.array(CORNERS)[:,None])**2)
    shape=np.einsum("ij,jk->ik",raw,residual)
    return f,dual,residual,shape


def contrast(log_norm,period):
    """Linear nuisance projection applied to a measured joint log amplitude."""
    f,dual,residual,shape=projector(period)
    if log_norm.ndim!=2 or log_norm.shape[1]!=len(f) or not np.isfinite(log_norm).all():
        raise ValueError("Misaligned log amplitudes")
    v=np.einsum("nj,jk->nk",log_norm,residual)
    beta=np.einsum("nj,kj->nk",log_norm,dual)
    # Improvement in mean squared residual over a pure nuisance fit. Each
    # template is tested at unit strength, including its physical curvature.
    gain=2.*np.einsum("nj,kj->nk",v,shape)/len(f)-np.mean(shape**2,axis=1)
    return beta,np.column_stack((gain,np.mean(v*v,axis=1),
                                 np.log2(np.asarray(CORNERS)[np.argmax(gain,axis=1)]),
                                 np.max(gain,axis=1)))


def descriptors(phys,period):
    if (period not in DURATIONS or phys.ndim!=3 or phys.shape[1:]!=(3,100*period)
            or not np.isfinite(phys).all()):
        raise ValueError("Expected finite 100 Hz three-component prefix only")
    # Explicit double-precision reductions avoid residual DC on constant rows.
    x=phys.astype(float)
    x-=x.mean(2,keepdims=True)
    n=x.shape[2]
    env=np.einsum("nct,nct->nt",x,x)/3.
    energy=np.mean(env,axis=1)
    valid=energy>1.e-30
    safe=np.where(valid,energy,1.)
    env/=safe[:,None]
    t=(np.arange(n)+.5)/n
    mu=np.mean(env*t,axis=1)
    spread=np.sqrt(np.maximum(np.mean(env*t**2,axis=1)-mu**2,0.))
    blocks=env.reshape(len(x),5,-1).mean(axis=2)
    rate=np.diff(x,axis=2)
    roughness=np.einsum("nct,nct->n",rate,rate)/(safe*3*(n-1))
    def log(v):
        return np.log10(np.maximum(1.e-12,v))
    raw=[.5*np.log10(np.maximum(1.e-30,energy)),.5*log(env.max(1)),mu,spread,
         .5*(log(blocks[:,-1])-log(blocks[:,0])),.5*log(blocks),.5*log(roughness)]
    # Only the current prefix contributes to its taper, centering and spectrum.
    taper=np.hanning(n)
    a=rfft(x*taper,axis=2,workers=1)[:,:,1:]
    power=(np.einsum("ncf,ncf->nf",a.real,a.real)+np.einsum("ncf,ncf->nf",a.imag,a.imag))
    total=np.maximum(power.sum(1),1.e-300)
    power/=total[:,None]
    f=np.arange(1,n//2+1,dtype=float)/period
    center=np.sum(f*power,axis=1)
    width=np.sqrt(np.maximum(np.sum(power*(f**2),axis=1)-center**2,0.))
    log_frequency=np.sum(np.log(f)*power,axis=1)
    coef,orth=contrast(.5*np.log(np.maximum(power[:,:20*period],1.e-24)),period)
    bands=[log(power[:,(f>lo)&(f<=hi)].sum(1)) for lo,hi in
           ((0.,2.),(2.,4.),(4.,8.),(8.,16.),(16.,32.))]
    entropy=-np.sum(power*np.log(np.maximum(1.e-24,power)),axis=1)/np.log(len(f))
    features=np.column_stack([*raw,center,log_frequency,width,coef[:,1:],*bands,entropy,orth])
    features[~valid]=0.
    features[~valid,0]=-15.
    if features.shape!=(len(x),len(NAMES)) or not np.isfinite(features).all():
        raise ArithmeticError("Invalid spectral features")
    return features


def run(src,root,study,batch):
    start=time.monotonic()
    folder=root/src
    n=len(metadata(folder,src,full=src!="ceed")[0])
    if src=="ceed":
        data=np.load(folder/"prefix.npy",mmap_mode="r")
        if data.shape!=(n,3,500):
            raise ValueError("Wrong CEED dimensions")
        def load(rows,d):
            return data[rows,:,:100*d]
    else:
        load=provider(folder,src,study,False)
    with np.load(folder/"meta.npz") as m:
        fac=m["phys_factor"] if "phys_factor" in m else np.ones((n,3))
    target=folder/"spectra.npy"
    tmp=target.with_suffix(".tmp.npy")
    out=np.lib.format.open_memmap(tmp,"w+","f4",(n,3,len(NAMES)))
    for j,d in enumerate(DURATIONS):
        for i in range(0,n,batch):
            ix=slice(i,min(n,i+batch))
            raw=load(ix,d).astype(float)
            if raw.shape[-1]!=100*d:
                raise ValueError("Input horizon mismatch")
            out[ix,j]=descriptors(raw*fac[ix,:,None],d)
        print(src,d,"s,",n,"rows, elapsed",round(time.monotonic()-start,2),flush=True)
    out.flush()
    del out
    tmp.replace(target)
    (folder/"spectra.json").write_text(json.dumps(NAMES))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("tags",nargs="+",choices=tuple(THRESHOLDS)+("ceed",))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--batch",type=int,default=2048)
    args=p.parse_args()
    for tag in args.tags:
        run(tag,args.root,args.study,args.batch)
