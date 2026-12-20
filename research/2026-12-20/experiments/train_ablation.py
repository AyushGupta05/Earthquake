"""Match the training configuration in train_response. No model or epoch selection."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.ablation import KINDS, SUPERVISED, VariantModel
from experiments.local_fit import Data, PRIMARY, scalar_config, digest_array
from experiments.response import training_prior


def predict(net, data, idx, j, sta, noise, kind):
    if kind=="measured":
        return net(*data.batch(idx,j,sta),background=noise[idx])
    return net(*data.batch(idx,j,sta))


def fit(data,ix,sta,noise,kind,seed,args):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = VariantModel(sta.shape[1],args.width,training_prior(data.y.cpu().numpy()[ix]),kind)
    net = net.to(data.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=1.e-4)
    total = args.epochs*math.ceil(len(ix)/args.batch)
    warm = max(1,min(1000,total//20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,lambda t:min(1.,(t+1)/warm)*.5*(1+math.cos(math.pi*min(1.,t/total))))
    aux = 0. if kind=="conditional" else .15
    weights = torch.tensor([1.,aux,aux,.15],device=data.device)
    hist = []
    for epoch in range(args.epochs):
        epoch_loss = torch.zeros(4,device=data.device)
        for idx in torch.as_tensor(rng.permutation(ix),device=data.device).split(args.batch):
            target = data.y[idx]
            opt.zero_grad(set_to_none=True)
            for j in range(3):
                dist,n = predict(net,data,idx,j,sta,noise,kind)
                a = dist.losses(target)
                error = F.smooth_l1_loss(n,noise[idx]) if kind in SUPERVISED else a.new_zeros(())
                loss = torch.cat((a,error.reshape(1)))/3.
                (weights*loss).sum().backward()
                epoch_loss += loss.detach()*len(idx)
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            sched.step()
        value = epoch_loss.cpu().numpy()/len(ix)
        if not np.isfinite(value).all():
            raise ArithmeticError(f"Nonfinite loss in epoch {epoch+1}")
        hist.append(value)
    return net.eval(),np.stack(hist)


@torch.inference_mode()
def infer(net,data,te,sta,noise,kind,args):
    edges = torch.arange(-5,97,dtype=torch.float32,device=data.device)/10-.05
    pmf = np.empty((len(te),3,101),dtype="f4")
    background = np.full((len(te),3),np.nan,"f4")
    for start in range(0,len(te),args.batch):
        span = slice(start,start+args.batch)
        idx = torch.as_tensor(te[span],device=data.device)
        for j in range(3):
            dist,n = predict(net,data,idx,j,sta,noise,kind)
            v = dist.cdf(edges)
            pmf[span,j] = (v[:,1:]-v[:,:-1]).clamp_min(0).cpu().numpy()
            if n is not None:
                background[span,j] = n.cpu().numpy()
    if not np.isfinite(pmf).all() or (pmf.sum(-1)<=0).any():
        raise ArithmeticError("Invalid held-out distribution")
    return pmf.astype("f2"),background


def run(args):
    sys.path.insert(0,str(args.study.resolve()))
    os.environ["TAILWORK_MAXLOGR"] = "3.4"
    folder = args.root/"geofon_ablation"
    folder.mkdir(parents=True,exist_ok=True)
    data = Data(args.root/"geofon",args.study,"geofon",args.device)
    n = np.load(args.root/"geofon"/"background_loga.npy")
    if n.shape!=(data.n,) or not np.isfinite(n).all():
        raise ValueError("Missing training targets")
    noise = torch.as_tensor(n,dtype=torch.float32,device=data.device)
    config = scalar_config(data,args)
    standard = json.loads((args.root/"geofon_response"/"response_config.json").read_text())
    if standard!=dict(config,aux=.15):
        raise ValueError("Input or settings changed")
    config.update(background=digest_array(n),files=[
        sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("ablation.py","train_ablation.py","response.py")])
    dest = folder/"settings.json"
    if dest.exists() and json.loads(dest.read_text())!=config:
        raise ValueError("Configuration mismatch")
    dest.write_text(json.dumps(config,indent=2)+"\n")
    for kind in args.kinds:
        sub = folder/kind
        sub.mkdir(exist_ok=True)
        for f in args.folds:
            tr,te = np.flatnonzero(data.fold!=f),np.flatnonzero(data.fold==f)
            sta = data.station(tr)
            for seed in args.seeds:
                key = sub/f"f{f}_s{seed}.npz"
                if key.exists():
                    with np.load(key) as a:
                        if not np.array_equal(te,a["idx"]) or int(a["n_train"])!=len(tr):
                            raise ValueError("Fold mismatch")
                    continue
                start = time.monotonic()
                model,hist = fit(data,tr,sta,noise,kind,seed,args)
                p,pre = infer(model,data,te,sta,noise,kind,args)
                torch.save(model.cpu().state_dict(),key.with_suffix(".pt"))
                tmp = key.with_suffix(".part.npz")
                np.savez(tmp,idx=te,n_train=len(tr),pmf=p,background=pre,
                         losses=hist,n_params=sum(y.numel() for y in model.parameters()))
                tmp.replace(key)
                print("wrote",key,hist[-1].round(4),round(time.monotonic()-start,1),flush=True)
                del model


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study",type=Path)
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--kinds",choices=KINDS,nargs="+",default=KINDS)
    ap.add_argument("--folds",type=int,choices=range(5),nargs="+",default=range(5))
    ap.add_argument("--seeds",type=int,choices=PRIMARY,nargs="+",default=PRIMARY)
    ap.set_defaults(catalogue="geofon",width=.5,epochs=10,batch=1024)
    run(ap.parse_args())
