"""Recover the original three-network posterior for training probes or strict inputs."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.prefix_check import provider
from experiments.replay import THRESHOLDS,DURATIONS,median,load_models,pmf,inputs


@torch.inference_mode()
def extract(study,weights,src,root,device,training,trigger=False):
    sys.path.insert(0,str(study.resolve()))
    from common import amplitude_features
    start=time.monotonic()
    folder=root/src
    if trigger and (training or src!="chile"):
        raise ValueError("The trigger is a separate one-second Chile evaluation")
    stage="trigger" if trigger else "prefix"
    times=DURATIONS[:1] if trigger else DURATIONS
    wave,scale,static,fold,factor=inputs(folder)
    if not training:
        load=provider(folder,src,study,trigger)
        target=folder/f"check_mix_{stage}.npy"
        with np.load(folder/f"check_{stage}_extended.npz") as z:
            ref=z["mix"]
        if target.exists():
            np.testing.assert_array_equal(median(np.load(target,mmap_mode="r")),ref)
            print(src,"strict mixture already checked",flush=True)
            return
        temp=target.with_suffix(".part.npy")
        strict=np.lib.format.open_memmap(temp,"w+","f2",(len(fold),len(times),101))
    edges=torch.arange(-5,97,dtype=torch.float32,device=device)/10-.05
    for f in range(5):
        if training:
            with np.load(folder/"pricing"/f"panel{f}.npz") as z:
                ix,r=z["ix"],z["r"]
            if (fold[ix]==f).any():
                raise ValueError("Training panel includes evaluation sequences")
            out=folder/"pricing"/f"mix{f}.npy"
            if out.exists():
                np.testing.assert_array_equal(median(np.load(out)),r)
                continue
            p=np.empty((len(ix),3,101),"f2")
        else:
            ix=np.flatnonzero(fold==f)
        train=static[fold!=f]
        sta=((static-train.mean(0))/train.std(0).clamp_min(1.e-3)).clamp(-10,10)
        net=load_models(study,weights/src,"mix",sta.shape[1],f,device)
        batch=896 if training else 1024
        for pos in range(0,len(ix),batch):
            block=slice(pos,min(len(ix),pos+batch))
            rows=ix[block]
            st=sta[rows].to(device)
            if training:
                x=torch.from_numpy(wave[rows]).float()*scale[rows,None,None]
            for j,d in enumerate(times):
                raw=x[:,:,:d*100] if training else torch.from_numpy(load(rows,d)).float()
                phys=(raw-raw.mean(-1,keepdim=True))*factor[rows,:,None]
                shape,a,inv=amplitude_features(phys.to(device))
                dur=torch.full((len(rows),),j,dtype=torch.long,device=device)
                q=pmf(net,shape,a,inv,st,dur,edges).cpu().numpy().astype("f2")
                if training:
                    p[block,j]=q
                else:
                    strict[rows,j]=q
        if training:
            np.testing.assert_array_equal(median(p),r)
            pending=out.with_suffix(".part.npy")
            np.save(pending,p)
            pending.replace(out)
        print(src,"training" if training else "strict",f,len(ix),round(time.monotonic()-start,1),flush=True)
    if not training:
        strict.flush()
        np.testing.assert_array_equal(median(strict),ref)
        del strict
        temp.replace(target)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("tags",nargs="+",choices=tuple(THRESHOLDS))
    p.add_argument("--device",default="cpu")
    p.add_argument("--strict",action="store_true")
    p.add_argument("--trigger",action="store_true")
    p.add_argument("--root",type=Path,default=Path(".cache"))
    args=p.parse_args()
    for tag in args.tags:
        extract(args.study,args.weights,tag,args.root,args.device,
                not (args.strict or args.trigger),args.trigger)
