"""Strict-prefix local training of matched amplitude response models."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.local_fit import Data, PRIMARY, infer, scalar_config
from experiments.response import FAMILIES, ResponseModel, training_prior


def train(data, ix, sta, args, kind, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = ResponseModel(sta.shape[1], args.width, training_prior(data.y.cpu().numpy()[ix]), kind)
    net = net.to(data.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.0001)
    total = args.epochs*math.ceil(len(ix)/args.batch)
    warm = max(1, min(1000, total//20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(1., (t+1)/warm)*.5*(1+math.cos(math.pi*min(1., t/total))))
    weights = torch.tensor([1., args.aux, args.aux], device=data.device)
    hist = []
    start = time.monotonic()
    for epoch in range(args.epochs):
        perm = torch.as_tensor(rng.permutation(ix), device=data.device)
        loss_sum = torch.zeros(3, device=data.device)
        for idx in perm.split(args.batch):
            target = data.y[idx]
            opt.zero_grad(set_to_none=True)
            for j in range(3):
                dist = net(*data.batch(idx,j,sta))
                loss = dist.losses(target)/3.
                (weights*loss).sum().backward()
                loss_sum += loss.detach()*len(idx)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
            sched.step()
        means = loss_sum.cpu().numpy()/len(ix)
        if not np.isfinite(means).all():
            raise ArithmeticError("Nonfinite response likelihood")
        hist.append(means)
        print(f"   ep{epoch+1} training terms {means.round(4)} elapsed {time.monotonic()-start:.1f}s", flush=True)
    return net.eval(), np.stack(hist)


@torch.inference_mode()
def parameters(net, data, idx, sta):
    out = np.empty((len(idx), 3, 5), "f4")
    for start in range(0, len(idx), 1024):
        ids = torch.as_tensor(idx[start:start+1024],device=data.device)
        for j in range(3):
            d = net(*data.batch(ids,j,sta))
            pars = torch.cat([d.beta, d.floor, d.knee, d.scale, d.loc[:,40:41]], dim=1)
            out[start:start+len(ids), j] = pars.cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("catalogue", choices=("geofon","ceed","chile"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--kinds", choices=FAMILIES, nargs="+", default=FAMILIES)
    ap.add_argument("--folds", type=int, choices=range(5), nargs="+", default=range(5))
    ap.add_argument("--seeds", type=int, nargs="+", default=PRIMARY)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--width", type=float, default=.5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--aux", type=float, default=.15)
    args = ap.parse_args()
    sys.path.insert(0, str(args.study.resolve()))
    os.environ["TAILWORK_MAXLOGR"] = "3.4" if args.catalogue=="geofon" else "3.0"
    data = Data(args.root/args.catalogue, args.study, args.catalogue, args.device)
    config = dict(scalar_config(data,args), aux=args.aux)
    setting = args.out/"response_config.json"
    args.out.mkdir(parents=True,exist_ok=True)
    if setting.exists() and json.loads(setting.read_text()) != config:
        raise ValueError("Use a new folder")
    setting.write_text(json.dumps(config, indent=2)+"\n")
    for f in args.folds:
        train_ix = np.flatnonzero(data.fold!=f)
        test_ix = np.flatnonzero(data.fold==f)
        sta = data.station(train_ix)
        for kind in args.kinds:
            sub = args.out/kind
            sub.mkdir(exist_ok=True)
            for seed in args.seeds:
                path = sub/f"f{f}_s{seed}.npz"
                if path.exists():
                    with np.load(path) as old:
                        if not np.array_equal(old["idx"], test_ix):
                            raise ValueError("Fold assignments changed")
                    continue
                print(f"fold {f} {kind} seed {seed}", flush=True)
                net,hist = train(data,train_ix,sta,args,kind,seed)
                pmf = infer(net,data,test_ix,sta,args.batch)
                pars = parameters(net,data,test_ix,sta)
                torch.save(net.cpu().state_dict(),path.with_suffix(".pt"))
                tmp = path.with_suffix(".part.npz")
                np.savez(tmp, idx=test_ix, n_train=len(train_ix), pmf=pmf.astype("f2"),
                         params=pars, losses=hist, n_params=sum(p.numel() for p in net.parameters()))
                tmp.replace(path)
                del net


if __name__ == "__main__":
    main()
