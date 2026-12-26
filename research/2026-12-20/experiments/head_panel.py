"""Restore each archived training-panel member, and explicitly verify their old mean."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.replay import inputs,load_models,pmf,median,THRESHOLDS,DURATIONS
from experiments.replay_identity import file_id,signature
from experiments.screen import HEADS
from experiments.training_panel import stratify


def verify(heads,r,p,mix):
    if set(heads)!=set(HEADS) or any(x.shape!=p.shape or not np.isfinite(x).all()
                or x.min()<0. or x.sum(-1,dtype=float).min()<=0. for x in heads.values()):
        raise ValueError("Invalid head calibration")
    np.testing.assert_array_equal(heads["mix"],mix)
    np.testing.assert_array_equal(median(mix),r)
    avg = np.mean([heads[k] for k in HEADS],axis=0,dtype=float).astype(p.dtype)
    np.testing.assert_array_equal(avg,p)


def read_heads(folder,k,local=False):
    with np.load(folder/"pricing"/f"panel{k}.npz") as z:
        r,p,ix,w = [z[name] for name in ("r","p","ix","weight")]
        if local:
            heads = {name:z[name] for name in HEADS}
    if local:
        verify(heads,r,p,heads["mix"])
    else:
        with np.load(folder/"individual"/f"panel{k}.npz") as q:
            np.testing.assert_array_equal(q["ix"],ix)
            heads = {name:q[name] for name in HEADS}
        verify(heads,r,p,np.load(folder/"pricing"/f"mix{k}.npy"))
    return heads,ix,w


@torch.inference_mode()
def run(tag,folder,study,weights,device,batch):
    from common import amplitude_features
    wave,scale,st,fold,factor = inputs(folder)
    clock = time.monotonic()
    key = signature(study,weights,folder,tag,HEADS,device,batch,"pricing",24000)
    with np.load(folder/"meta.npz") as z:
        y = z["mag"]
    out = folder/"individual"
    out.mkdir(exist_ok=True)
    edges = torch.arange(-5,97,dtype=torch.float32,device=device)/10-.05
    for k in range(5):
        old = folder/"pricing"/f"panel{k}.npz"
        name = out/old.name
        stamp = hashlib.sha256((key+file_id(Path(__file__))+file_id(old)).encode()).hexdigest()
        if name.is_file():
            with np.load(name) as z:
                if str(z["inputs"])!=stamp:
                    raise ValueError("Inconsistent member cache")
            read_heads(folder,k)
            continue
        with np.load(old) as z:
            ix,w,p,r = (z[a] for a in ("ix","weight","p","r"))
        train = np.flatnonzero(fold!=k)
        ids,weight = stratify(train,y[train],THRESHOLDS[tag],24000,88243+k)
        np.testing.assert_array_equal(ix,ids)
        np.testing.assert_array_equal(weight,w)
        s = st[train]
        station = ((st[ix]-s.mean(0))/s.std(0).clamp_min(1.e-3)).clamp(-10,10)
        models = {h:load_models(study,weights/tag,h,st.shape[1],k,device) for h in HEADS[1:]}
        mix = np.load(folder/"pricing"/f"mix{k}.npy")
        heads = {"mix":mix,**{h:np.empty_like(mix) for h in HEADS[1:]}}
        for start in range(0,len(ix),batch):
            sl = slice(start,start+batch)
            rows = ix[sl]
            x = torch.from_numpy(wave[rows]).float()*scale[rows,None,None]
            static = station[sl].to(device)
            for j,d in enumerate(DURATIONS):
                a = x[:,:,:d*100]
                phys = (a-a.mean(-1,keepdim=True))*factor[rows,:,None]
                shape,amp,inv = amplitude_features(phys.to(device))
                dur = torch.full((len(rows),),j,dtype=torch.long,device=device)
                for h,m in models.items():
                    heads[h][sl,j] = pmf(m,shape,amp,inv,static,dur,edges).cpu().numpy()
        verify(heads,r,p,mix)
        tmp = name.with_suffix(".part.npz")
        np.savez(tmp,inputs=stamp,ix=ix,**heads)
        tmp.replace(name)
        print(tag,"verified members",k,"elapsed",round(time.monotonic()-clock,2),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("tags",nargs="+",choices=tuple(THRESHOLDS))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--batch",type=int,default=896)
    p.add_argument("--device",default="cpu")
    a = p.parse_args()
    os.environ["TAILWORK_MAXLOGR"] = "3.0"
    sys.path.insert(0,str(a.study.resolve()))
    for tag in a.tags:
        run(tag,a.root/tag,a.study,a.weights,a.device,a.batch)
