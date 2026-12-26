"""Compare path supervision and marginal likelihood constraints under strict slicing."""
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

from experiments.decision import CUTOFF
from experiments.local_fit import Data, PRIMARY, infer, scalar_config
from experiments.path_response import PathModel, VARIANTS, distance_targets
from experiments.response import training_prior
from experiments.training_panel import stratify


def train(data, tr, sta, distance, args, variant, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = PathModel(sta.shape[1],args.width,training_prior(data.y.cpu().numpy()[tr]),
                    variant,args.shape).to(data.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    total = args.epochs*math.ceil(len(tr)/args.batch)
    warm = max(1,min(1000,total//20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,lambda i:min(1.,(i+1)/warm)*.5*(1+math.cos(math.pi*min(1.,i/total))))
    weights = torch.tensor([1.,args.aux,args.aux],device=data.device)
    hist = []
    start = time.monotonic()
    for epoch in range(args.epochs):
        perm = torch.as_tensor(rng.permutation(tr),device=data.device)
        sums = torch.zeros(3,device=data.device)
        for idx in perm.split(args.batch):
            y = data.y[idx]
            label = distance[idx]
            opt.zero_grad(set_to_none=True)
            for j in range(3):
                dist = net(*data.batch(idx,j,sta))
                terms = dist.losses(y,label,variant)/3.
                (weights*terms).sum().backward()
                sums += terms.detach()*len(idx)
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            sched.step()
        terms = sums.cpu().numpy()/len(tr)
        if not np.isfinite(terms).all():
            raise ArithmeticError("Non-finite objective")
        hist.append(terms)
        print(f"  ep{epoch+1} terms {terms.round(4)} elapsed {time.monotonic()-start:.1f}s",flush=True)
    return net.eval(),np.stack(hist)


def run(args):
    sys.path.insert(0,str(args.study.resolve()))
    os.environ["TAILWORK_MAXLOGR"] = "3.4" if args.catalogue=="geofon" else "3.0"
    cat = args.catalogue
    d = Data(args.root/cat,args.study,cat,args.device)
    with np.load(args.root/cat/"meta.npz") as z:
        hyp,y = z["hyp_km"],z["mag"]
    config = dict(scalar_config(d,args),shape=args.shape,aux=args.aux,
                  source=sha256(Path(__file__).with_name("path_response.py").read_bytes()).hexdigest())
    setting = args.out/"config.json"
    args.out.mkdir(parents=True,exist_ok=True)
    if setting.exists() and json.loads(setting.read_text())!=config:
        raise ValueError("Use a new output folder")
    setting.write_text(json.dumps(config,indent=2)+"\n")
    for f in args.folds:
        tr,te = np.flatnonzero(d.fold!=f),np.flatnonzero(d.fold==f)
        labels,breaks = distance_targets(hyp,tr)
        distance = torch.as_tensor(labels,device=d.device)
        sta = d.station(tr)
        panel,w = stratify(tr,y[tr],5 if cat=="ceed" else CUTOFF[cat],24000,88243+f)
        rows = np.r_[te,panel]
        for name in args.variants:
            folder = args.out/name
            folder.mkdir(exist_ok=True)
            for seed in args.seeds:
                path = folder/f"f{f}_s{seed}.npz"
                if path.exists():
                    with np.load(path) as old:
                        if not np.array_equal(old["idx"],rows) or not np.array_equal(old["cuts"],breaks):
                            raise ValueError("Fold changed")
                    continue
                print(f"fold {f} {name} seed {seed}",flush=True)
                net,hist = train(d,tr,sta,distance,args,name,seed)
                q = infer(net,d,rows,sta,args.batch)
                torch.save(net.cpu().state_dict(),path.with_suffix(".pt"))
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp,idx=rows,n_train=len(tr),n_test=len(te),pmf=q.astype("f2"),
                         weight=w,cuts=breaks,losses=hist,n_params=sum(a.numel() for a in net.parameters()))
                tmp.replace(path)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study",type=Path)
    ap.add_argument("catalogue",choices=[k for k in CUTOFF if not k.endswith("_local")]+["ceed"])
    ap.add_argument("out",type=Path)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--folds",type=int,nargs="+",choices=range(5),default=range(5))
    ap.add_argument("--seeds",type=int,nargs="+",default=PRIMARY)
    ap.add_argument("--variants",nargs="+",choices=VARIANTS,default=VARIANTS)
    ap.add_argument("--shape",choices=("linear","static","clock"),default="static")
    ap.add_argument("--width",type=float,default=.5)
    ap.add_argument("--batch",type=int,default=1024)
    ap.add_argument("--aux",type=float,default=.15)
    ap.add_argument("--epochs",type=int,default=10)
    ap.add_argument("--device",default="cpu")
    run(ap.parse_args())
