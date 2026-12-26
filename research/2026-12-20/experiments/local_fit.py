"""Train smaller versions of the published project heads with actual prefix truncation.

All decisions on stored posteriors are separate. No early stopping, test loss,
validation outcomes or other records enter inference. CPU/MPS/CUDA, float32.
"""
import argparse
from hashlib import sha256
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.metrics import metadata
from experiments.bin_repair import exportable
from experiments.prefix_check import provider
from experiments.replay import DURATIONS
from experiments.screen import HEADS
from experiments.training_panel import stratify

PRIMARY = (219, 731, 1321)
EXTRA = (2237, 2437, 3163, 3529, 4001, 4027, 4423, 5711, 6469, 6733, 7121, 8387)


def digest_array(x):
    return sha256(np.ascontiguousarray(x).view("u1")).hexdigest()


class Data:
    """Prepare each deadline independently. Use the network's own amplitude features."""
    def __init__(self, folder, study, cat, device):
        from common import amplitude_features
        from models import distance_bin
        y, self.fold, self.ev, self.group = metadata(folder, cat, full=cat != "ceed")
        self.threshold = 7 if cat == "geofon" else 5
        self.device = device
        self.y = torch.tensor(y, dtype=torch.float32, device=device)
        self.n = len(y)
        with np.load(folder/"meta.npz") as m:
            st = m["static"]
            if "sta_lat" in m:
                st = np.column_stack([st, m["sta_lat"], m["sta_lon"]])
            if not np.isfinite(st).all():
                raise ValueError("Non-finite station features")
            self.st = torch.tensor(st, dtype=torch.float32)
            hyp = torch.tensor(m["hyp_km"], dtype=torch.float32)
            self.valid = torch.isfinite(hyp).to(device)
            self.rb = distance_bin(torch.nan_to_num(hyp, nan=50.)).to(device)
            fac = m["phys_factor"] if "phys_factor" in m else np.ones((len(y), 3), "f4")
        if cat == "ceed":
            raw = np.load(folder/"prefix.npy", mmap_mode="r")
            if raw.shape != (len(y), 3, 500) or raw.dtype != np.float32:
                raise ValueError("CEED waveforms missing or misaligned")
            def load(rows, deadline):
                return raw[rows, :, :100*deadline].copy()
        else:
            load = provider(folder, cat, study, False)
        self.inputs, signature = [], []
        for d in DURATIONS:
            a = [torch.empty((self.n, *dim), dtype=torch.float32, device=device)
                 for dim in [(3, 100*d), (), (8,)]]
            h = sha256()
            for lo in range(0, self.n, 4096):
                rows = slice(lo, min(lo+4096, self.n))
                # Subtract DC only inside this recording and this prefix.
                x = np.ascontiguousarray(load(rows, d), dtype="f4")
                if not np.isfinite(x).all():
                    raise ValueError("Bad waveform")
                h.update(x.view("u1"))
                phys = torch.from_numpy(x)
                phys = (phys-phys.mean(-1, keepdim=True))*torch.from_numpy(fac[rows, :, None]).float()
                for buf, value in zip(a, amplitude_features(phys)):
                    buf[rows] = value.to(device)
            self.inputs.append(a)
            signature.append(h.hexdigest())
        self.signature = signature + [digest_array(v) for v in (self.fold, self.ev, self.group, y,
                                                                  st, hyp.numpy(), fac)]
        self.panels = []
        for fold in range(5):
            tr = np.flatnonzero(self.fold != fold)
            self.panels.append(stratify(tr, y[tr], self.threshold, 24000, 88243+fold))

    def station(self, train):
        x = self.st[train]
        return ((self.st-x.mean(0))/x.std(0).clamp_min(.001)).clamp(-10, 10).to(self.device)

    def batch(self, ix, j, sta):
        # Ground-truth distance is deliberately absent from this tuple.
        d = torch.full((len(ix),), j, dtype=torch.long, device=self.device)
        return (*(a[ix] for a in self.inputs[j]), sta[ix], d)


def neg_ll(dist, head, y, valid, rb):
    if head in ("eqdgr", "mixdgr"):
        return -torch.where(valid, dist.log_prob_joint(y, rb), dist.log_prob_label(y)).mean()
    if head == "mix" and y.device.type == "mps":
        # log_ndtr is unavailable on MPS. Keep the exact stable likelihood and autograd.
        from models import Mixture
        cpu = Mixture(dist.logit_w.cpu(), dist.mu.cpu(), dist.sigma.cpu())
        return -cpu.log_prob_label(y.cpu()).mean().to(y.device)
    return -dist.log_prob_label(y).mean()


def build(head, n_static, width):
    from models import MagnitudeModel
    return MagnitudeModel(head, n_static, k=6, width_mult=width)


def train(data, head, seed, train_ix, sta, epochs, batch, width):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build(head, sta.shape[1], width).to(data.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=1.e-4)
    total = epochs*math.ceil(len(train_ix)/batch)
    warm = max(1, min(1000, total//20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(1., (t+1)/warm)*.5*(1+math.cos(math.pi*min(1., t/total))))
    history = []
    net.train()
    start = time.monotonic()
    for epoch in range(epochs):
        perm = torch.as_tensor(rng.permutation(train_ix), device=data.device)
        running = torch.zeros((), device=data.device)
        for ix in perm.split(batch):
            y, valid, rb = (a[ix] for a in (data.y, data.valid, data.rb))
            opt.zero_grad(set_to_none=True)
            for j in range(3):
                dist = net(*data.batch(ix, j, sta))
                loss = neg_ll(dist, head, y, valid, rb) / 3
                loss.backward()
                running += loss.detach()*len(ix)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
            sched.step()
        nll = float(running)/len(train_ix)
        if not np.isfinite(nll):
            raise RuntimeError(f"Nonfinite training loss, epoch {epoch}")
        history.append(nll)
        print(f"   ep{epoch+1} training NLL {nll:.5f} elapsed {time.monotonic()-start:.1f}s", flush=True)
    return net.eval(), history


@torch.inference_mode()
def infer(net, data, ix, sta, batch):
    edges = torch.arange(-5, 97, dtype=torch.float32, device=data.device)/10-.05
    out = np.empty((len(ix), 3, 101), dtype="f4")
    net.eval()
    for k in range(0, len(ix), batch):
        rows = torch.as_tensor(ix[k:k+batch], device=data.device)
        for j in range(3):
            dist = net(*data.batch(rows, j, sta))
            v = dist.cdf(edges)
            q = exportable((v[:,1:]-v[:,:-1]).clamp_min(0),v[:,0],v[:,-1])
            out[k:k+len(rows), j] = q.cpu().numpy()
    if not np.isfinite(out).all() or (out.sum(-1) <= 0).any():
        raise RuntimeError("Invalid forecast")
    return out


def scalar_config(data, args):
    # TAILWORK_MAXMAG only affects common.py's unused GRID and PMF_CENTERS.
    # infer() constructs the same 102 edges explicitly for every catalogue.
    return dict(catalogue=args.catalogue, batch=args.batch, epochs=args.epochs,
                width=args.width, prefix_digest=data.signature, version=1,
                training="all-three", distance_maxlog=os.getenv("TAILWORK_MAXLOGR", "3.0"),
                study=[sha256((args.study / name).read_bytes()).hexdigest()
                       for name in ("models.py", "common.py")])


def implementation(device):
    """Code used in the optimizer, preprocessing, histogram export and row selection."""
    sources = [inspect.getsource(v) for v in (Data,stratify,neg_ll,build,train,infer,exportable)]
    sources.extend((str(torch.__version__),np.__version__,str(device)))
    return sha256("\n".join(sources).encode()).hexdigest()


def ensure_config(out,config):
    out.mkdir(parents=True, exist_ok=True)
    setting = out/"config.json"
    if setting.exists():
        if json.loads(setting.read_text()) != config:
            raise ValueError("Use a new directory when data or hyperparameters change")
        return
    if any(out.rglob("f*_s*.npz")) or any(out.rglob("f*_s*.pt")):
        raise ValueError("Use a fresh directory for training without a matching configuration")
    with setting.open("x") as stream:
        stream.write(json.dumps(config,indent=2)+"\n")


def fit_predict(data, args):
    out = args.out
    ensure_config(out,scalar_config(data,args))
    sidecar = out/"implementation.sha256"
    key = implementation(data.device)
    if sidecar.is_file():
        if sidecar.read_text().strip()!=key:
            raise ValueError("Training implementation changed. Use a fresh directory.")
    elif any(out.rglob("f*_s*.npz")) or any(out.rglob("f*_s*.pt")):
        raise ValueError("Existing training outputs lack a pinned implementation.")
    else:
        with sidecar.open("x") as stream:
            stream.write(key+"\n")
    for f in args.folds:
        tr = np.flatnonzero(data.fold != f)
        te = np.flatnonzero(data.fold == f)
        panel, _ = data.panels[f]
        idx = np.r_[te, panel]
        sta = data.station(tr)
        for h in args.heads:
            folder = out/h
            folder.mkdir(exist_ok=True)
            for seed in args.seeds:
                file = folder/f"f{f}_s{seed}"
                dest = file.with_suffix(".npz")
                if dest.exists():
                    with np.load(dest) as old:
                        if (not np.array_equal(old["idx"], idx) or int(old["n_train"])!=len(tr)
                                or not file.with_suffix(".pt").is_file()):
                            raise ValueError("Saved indices or model archive changed")
                    continue
                print(f"fold {f} {h} seed {seed} n={len(tr)}", flush=True)
                net, hist = train(data, h, seed, tr, sta, args.epochs, args.batch, args.width)
                prob = infer(net, data, idx, sta, args.batch)
                torch.save(net.cpu().state_dict(), file.with_suffix(".pt"))
                tmp = file.with_suffix(".part.npz")
                np.savez(tmp, idx=idx, pmf=prob.astype("f2"), n_train=len(tr),
                         losses=np.asarray(hist), n_params=sum(p.numel() for p in net.parameters()))
                tmp.replace(dest)
                del net, prob


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("catalogue", choices=("geofon", "ceed"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--heads", nargs="+", choices=HEADS, default=HEADS)
    ap.add_argument("--seeds", type=int, nargs="+", default=PRIMARY)
    ap.add_argument("--folds", type=int, nargs="+", choices=range(5), default=range(5))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--width", type=float, default=.5)
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()
    sys.path.insert(0, str(args.study.resolve()))
    os.environ["TAILWORK_MAXLOGR"] = "3.4" if args.catalogue == "geofon" else "3.0"
    print("Preparing", args.catalogue, args.device, flush=True)
    data = Data(args.root/args.catalogue, args.study, args.catalogue, args.device)
    fit_predict(data, args)


if __name__ == "__main__":
    main()
