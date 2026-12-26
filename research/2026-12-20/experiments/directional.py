"""P27. Which energy profiles can come from a common direction in a 3-C prefix?"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from experiments.metrics import metadata
from experiments.prefix_check import provider
from experiments.replay import DURATIONS,THRESHOLDS


FREQUENCIES = (1,2,4,8,16,32)
TIMES = tuple(range(1,10))
CUTS = tuple(f"time_{v}0" for v in TIMES)+tuple(f"freq_{v}" for v in FREQUENCIES)
POWER = tuple("power_"+s for s in CUTS)
MARGINAL = tuple(f"{s}_{k}" for s in CUTS for k in ("min","mid","max"))
COUPLED = tuple(f"{s}_{k}" for s in ("time","freq","sum","diff")
                for k in ("min","mid","max","lower_gap","upper_gap"))
NAMES = ("rank","logvolume",*POWER,*MARGINAL,*COUPLED)
RCOND = 1.e-10


def whiten(x):
    # Subtracting one sample before centering makes constant traces exact zeros.
    v = np.asarray(x,float)
    if v.ndim!=3 or v.shape[1]!=3 or v.shape[2]<2 or not np.isfinite(v).all():
        raise ValueError("Expected finite 3-component recordings")
    v = v-v[:,:,:1]
    v -= v.mean(2,keepdims=True)
    scale = np.max(abs(v),axis=(1,2))
    u = v/np.where(scale>0.,scale,1.)[:,None,None]
    cov = np.einsum("bik,bjk->bij",u,u)
    eigen,axes = np.linalg.eigh(cov)
    active = eigen>RCOND*eigen[:,[-1]]
    rank = active.sum(1)
    safe = np.where(active,eigen,1.)
    q = np.einsum("bji,bjk->bik",axes,u)*(active/np.sqrt(safe))[:,:,None]
    # Only the full-rank branch has a volume with a known determinant response.
    amplitude = np.log10(np.where(scale>0.,scale,1.))+np.log10(safe/x.shape[2]).mean(1)/2.
    amplitude[rank<3] = -15.
    mass = np.where(active,eigen,0.)
    mass /= np.where(rank>0,mass.sum(1),1.)[:,None]
    return q,rank,amplitude,mass


def matrices(x,d):
    if d not in DURATIONS or np.ndim(x)!=3 or x.shape[1:]!=(3,d*100):
        raise ValueError("Supply exactly the requested 100 Hz deadline")
    q,rank,a,weight = whiten(x)
    # Total scatter at a shorter deadline, about its own mean.
    z = q.reshape(len(q),3,10,-1)[:,:,:-1,:]
    length = z.shape[-1]*np.arange(1,10)
    mean = np.cumsum(z.sum(3),axis=2)/np.sqrt(length)[None,None,:]
    growth = np.cumsum(np.einsum("bitk,bjtk->btij",z,z),axis=1)
    growth -= np.einsum("bit,bjt->btij",mean,mean)
    # One-sided Parseval mass. Drop DC. All queried bands end before Nyquist.
    bands = np.fft.rfft(q,axis=2,norm="ortho")[:,:,1:32*d+1]*np.sqrt(2.)
    pieces = []
    prev = 0
    for f in FREQUENCIES:
        part = bands[:,:,prev:f*d]
        pieces.append(np.einsum("bik,bjk->bij",part.real,part.real)
                     +np.einsum("bik,bjk->bij",part.imag,part.imag))
        prev = f*d
    freq = np.cumsum(np.stack(pieces,axis=1),axis=1)
    return np.concatenate([growth,freq],axis=1),rank,a,weight


def descriptors(x,d):
    b,rank,a,weight = matrices(x,d)
    power = np.einsum("btii,bi->bt",b,weight)
    values = np.linalg.eigvalsh(b)
    nt = len(TIMES)
    # In rank-deficient data the matrices use zero padding, including in the
    # comparison of time minus frequency. The eigenvalue bound then includes 0.
    u,v = b[:,:nt].mean(1),b[:,nt:].mean(1)
    terms = np.stack((u,v,u+v,u-v),axis=1)
    eig = np.linalg.eigvalsh(terms)
    lo,hi = eig[:,:,0],eig[:,:,2]
    t,f = values[:,:nt].mean(1),values[:,nt:].mean(1)
    lower = lo-np.column_stack((t[:,0],f[:,0],lo[:,0]+lo[:,1],lo[:,0]-hi[:,1]))
    upper = np.column_stack((t[:,2],f[:,2],hi[:,0]+hi[:,1],hi[:,0]-lo[:,1]))-hi
    paired = np.concatenate([eig,lower[:,:,None],upper[:,:,None]],axis=2)
    tol = 1.e-5
    if (values.min()< -tol or values.max()>1.+tol or min(lower.min(),upper.min())< -tol
            or np.diff(values[:,:nt],axis=1).min()< -tol
            or np.diff(values[:,nt:],axis=1).min()< -tol):
        raise ArithmeticError("Inconsistent energy intervals")
    out = np.column_stack((rank,a,power,values.reshape(len(x),-1),paired.reshape(len(x),-1)))
    if not np.isfinite(out).all() or out.shape!=(len(x),len(NAMES)):
        raise ArithmeticError("Incomplete directional descriptors")
    return out


def key(trigger):
    return "direction_trigger" if trigger else "direction"


def load(folder,n,trigger=False):
    name = key(trigger)
    data = np.load(folder/(name+".npy"),mmap_mode="r")
    if tuple(json.loads((folder/(name+".json")).read_text()))!=NAMES or (
            data.shape!=(n,1 if trigger else 3,len(NAMES))):
        raise ValueError("Invalid directional descriptor cache")
    return data


def run(src,root,study,batch,trigger=False):
    if batch<=0 or (trigger and src!="chile"):
        raise ValueError("Check batch and source")
    folder = root/src
    start = time.monotonic()
    n = len(metadata(folder,src,full=src!="ceed")[0])
    if src=="ceed":
        data = np.load(folder/"prefix.npy",mmap_mode="r")
        if data.shape!=(n,3,500):
            raise ValueError("Invalid CEED data")
        def fetch(ix,d):
            return data[ix,:,:100*d]
    else:
        fetch = provider(folder,src,study,trigger)
    with np.load(folder/"meta.npz") as z:
        fac = z["phys_factor"] if "phys_factor" in z else np.ones((n,3))
    name = key(trigger)
    tmp = folder/(name+".tmp.npy")
    dur = (1,) if trigger else DURATIONS
    result = np.lib.format.open_memmap(tmp,"w+","f4",(n,len(dur),len(NAMES)))
    for j,d in enumerate(dur):
        for s in range(0,n,batch):
            rows = slice(s,min(n,s+batch))
            result[rows,j] = descriptors(fetch(rows,d).astype(float)*fac[rows,:,None],d)
        print(src,name,d,np.bincount(result[:,j,0].astype(int),minlength=4),
              "elapsed",round(time.monotonic()-start,2),flush=True)
    result.flush()
    del result
    tmp.replace(folder/(name+".npy"))
    (folder/(name+".json")).write_text(json.dumps(NAMES))
    load(folder,n,trigger)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("tags",nargs="+",choices=tuple(THRESHOLDS)+("ceed",))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--batch",type=int,default=2048)
    arg = p.parse_args()
    for tag in arg.tags:
        run(tag,arg.root,arg.study,arg.batch)
        if tag=="chile":
            run(tag,arg.root,arg.study,arg.batch,True)
