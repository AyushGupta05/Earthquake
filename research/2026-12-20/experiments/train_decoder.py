"""Train a small causal patch decoder on the GEOFON development folds."""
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

from experiments.decoder import Decoder, KINDS, tokenize
from experiments.local_fit import PRIMARY, digest_array
from experiments.metrics import metadata
from experiments.prefix_check import provider
from experiments.replay import DURATIONS
from experiments.response import training_prior


def build_features(prefixes,factor):
    """Preprocess only a list of independently acquired deadline prefixes.

    Preserve the first version of each patch. The running amplitude and
    endpoint summaries use exactly that deadline's independently resampled input.
    """
    from common import amplitude_features
    if len(prefixes) not in (1,2,3):
        raise ValueError("Need a prefix for each deadline")
    segments,amplitudes,ratios = [],[],[]
    start = 0
    for sec,x in zip(DURATIONS,prefixes):
        if x.shape!=(len(factor),3,sec*100):
            raise ValueError("Wrong prefix length")
        segments.append(x[:,:,start:]*factor[:,:,None])
        start = x.shape[-1]
        phys = (x-x.mean(-1,keepdim=True))*factor[:,:,None]
        _,amp,inv = amplitude_features(phys)
        amplitudes.append(amp)
        ratios.append(inv)
    return tokenize(torch.cat(segments,2)),torch.stack(amplitudes,1),torch.stack(ratios,1)


class SequenceData:
    def __init__(self,folder,study,cat,device):
        y,self.fold,ev,group = metadata(folder,cat,full=True)
        self.device = device
        self.y = torch.tensor(y,dtype=torch.float32,device=device)
        with np.load(folder/"meta.npz") as m:
            st = np.column_stack([m["static"],m["sta_lat"],m["sta_lon"]]).astype("f4")
            fac = m["phys_factor"].astype("f4")
        if not np.isfinite(st).all() or not np.isfinite(fac).all():
            raise ValueError("Check metadata")
        self.st = torch.from_numpy(st)
        load = provider(folder,cat,study,False)
        self.inputs = [torch.empty(len(y),*dim,dtype=torch.float32,device=device)
                       for dim in ((20,85),(3,),(3,8))]
        fingerprint = sha256()
        for start in range(0,len(y),2048):
            s = slice(start,min(start+2048,len(y)))
            def raw(sec):
                x = np.asarray(load(s,sec),dtype="f4",order="C")
                if not np.isfinite(x).all():
                    raise ValueError("Non-finite signal")
                fingerprint.update(x.view("u1"))
                return torch.from_numpy(x)
            batch = build_features([raw(sec) for sec in DURATIONS],torch.from_numpy(fac[s]))
            for dst,v in zip(self.inputs,batch):
                if not torch.isfinite(v).all():
                    raise ValueError("Check token inputs")
                dst[s] = v.to(device)
        self.keys = [fingerprint.hexdigest()]+[digest_array(x) for x in (st,fac,y,self.fold,ev,group)]

    def station(self,tr):
        x = self.st[tr]
        return ((self.st-x.mean(0))/x.std(0).clamp_min(1.e-3)).clamp(-10,10).to(self.device)

    def batch(self,idx,sta):
        return (*(v[idx] for v in self.inputs),sta[idx])


def train(data,tr,sta,kind,seed,args):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Decoder(sta.shape[1],training_prior(data.y.cpu().numpy()[tr]),kind).to(data.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    total = args.epochs*math.ceil(len(tr)/args.batch)
    warm = max(1,min(1000,total//20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,lambda t: min(1.,(t+1)/warm)*.5*(1+math.cos(math.pi*min(1.,t/total))))
    weights = torch.tensor([1.,.15,.15,.15],device=data.device)
    start = time.monotonic()
    hist = []
    net.train()
    for epoch in range(args.epochs):
        order = torch.as_tensor(rng.permutation(tr),device=data.device)
        value = torch.zeros(4,device=data.device)
        for idx in order.split(args.batch):
            opt.zero_grad(set_to_none=True)
            x = data.batch(idx,sta)
            terms = net.terms(net(*x),data.y[idx],x[1])
            (weights*terms).sum().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            sched.step()
            value += terms.detach()*len(idx)
        mean = value.cpu().numpy()/len(tr)
        if not np.isfinite(mean).all():
            raise ValueError("Nonfinite training loss")
        hist.append(mean)
        print(f" ep{epoch+1} train {mean.round(4)} elapsed {time.monotonic()-start:.1f}s",flush=True)
    return net.eval(),np.stack(hist)


@torch.inference_mode()
def infer(net,data,sta,te,batch):
    out = np.empty((len(te),3,101),"f4")
    growth = np.zeros((len(te),2,2),"f4")
    discrepancy = np.zeros(2)
    for i in range(0,len(te),batch):
        ids = torch.as_tensor(te[i:i+batch],device=data.device)
        x,a,v,s = data.batch(ids,sta)
        pred = net(x,a,v,s)
        p = net.masses(pred).reshape(len(ids),3,-1)
        # Test causality by physically removing the later tokens for every record.
        for j,k in enumerate((4,12)):
            earlier = net(x[:,:k],a[:,:j+1],v[:,:j+1],s)
            short = net.masses(earlier).reshape(len(ids),j+1,-1)
            discrepancy[j] = max(discrepancy[j],float((p[:,j]-short[:,j]).abs().max()))
        out[i:i+len(ids)] = p.cpu().numpy()
        if pred[1] is not None:
            law,(m,sd) = pred
            # Mixture mean and second moment of later growth, using no label.
            mean = (law.p*m).sum(-1).reshape(-1,3)[:,:2]
            second = (law.p*(m.square()+sd.square())).sum(-1).reshape(-1,3)[:,:2]
            growth[i:i+len(ids)] = torch.stack((mean,second),-1).cpu().numpy()
    if not np.isfinite(out).all() or (out<0).any() or (out.sum(-1)<=0).any():
        raise ValueError("Invalid probabilities")
    if discrepancy.max()>2.e-5 or not np.isfinite(growth).all():
        raise ValueError(f"Inspect causality or numerical error {discrepancy}")
    return out,growth,discrepancy


def run(args):
    torch.set_num_threads(args.threads)
    sys.path.insert(0,str(args.study.resolve()))
    os.environ["TAILWORK_MAXLOGR"] = "3.4" if args.catalogue=="geofon" else "3.0"
    args.out.mkdir(parents=True,exist_ok=True)
    data = SequenceData(args.root/args.catalogue,args.study,args.catalogue,args.device)
    hashes = [sha256(path.read_bytes()).hexdigest() for path in
              (args.study/"models.py",args.study/"common.py",Path(__file__).with_name("decoder.py"))]
    cfg = dict(catalogue=args.catalogue,width=64,epochs=args.epochs,batch=args.batch,digest=data.keys,
               sources=hashes,seeds=list(PRIMARY),device=args.device)
    config = args.out/"config.json"
    if config.exists() and json.loads(config.read_text())!=cfg:
        raise ValueError("Configuration changed")
    config.write_text(json.dumps(cfg,indent=2)+"\n")
    np.save(args.out/"observed.npy",data.inputs[1].cpu().numpy())
    for seed in args.seeds:
        for f in args.folds:
            te,tr = np.flatnonzero(data.fold==f),np.flatnonzero(data.fold!=f)
            sta = data.station(tr)
            for kind in args.kinds:
                path = args.out/kind/f"f{f}_s{seed}.npz"
                path.parent.mkdir(exist_ok=True)
                if path.exists():
                    with np.load(path) as old:
                        if not np.array_equal(old["idx"],te):
                            raise ValueError("Incompatible fold")
                    continue
                print("training",f,kind,seed,len(tr),flush=True)
                net,hist = train(data,tr,sta,kind,seed,args)
                q,g,d = infer(net,data,sta,te,args.batch)
                temp = path.with_suffix(".partial.npz")
                np.savez(temp,idx=te,losses=hist,pmf=q.astype("f2"),growth=g,diff=d,n_train=len(tr),
                         n_params=sum(p.numel() for p in net.parameters()))
                torch.save(net.cpu().state_dict(),path.with_suffix(".pt"))
                temp.replace(path)
                print("wrote",path,"causal max",d,flush=True)
                del net


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study",type=Path)
    ap.add_argument("catalogue",choices=("geofon","chile","instance","stead","cwa"))
    ap.add_argument("out",type=Path)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--threads",type=int,default=3)
    ap.add_argument("--seeds",type=int,nargs="+",choices=PRIMARY,default=PRIMARY)
    ap.add_argument("--folds",type=int,nargs="+",choices=range(5),default=range(5))
    ap.add_argument("--kinds",nargs="+",choices=KINDS,default=KINDS)
    ap.add_argument("--epochs",type=int,default=10)
    ap.add_argument("--batch",type=int,default=1024)
    run(ap.parse_args())
