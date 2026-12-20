"""Transfer the fixed static response to new catalogues without retraining on evaluations."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.decision import CUTOFF
from experiments.local_fit import Data, PRIMARY, scalar_config, infer
from experiments.response import training_prior, ResponseModel
from experiments.train_response import train
from experiments.training_panel import stratify

DATASETS = ("geofon","chile","instance","cwa","stead","ceed")


def run(args):
    sys.path.insert(0,str(args.study.resolve()))
    cat = args.catalogue
    os.environ["TAILWORK_MAXLOGR"] = "3.4" if cat=="geofon" else "3.0"
    folder = args.root/(cat+"_ordered")
    folder.mkdir(parents=True,exist_ok=True)
    setting = folder/"config.json"
    print("Preparing static amplitude response",cat,flush=True)
    data = Data(args.root/cat,args.study,cat,args.device)
    cfg = dict(scalar_config(data,args),aux=args.aux,kind="static",
               head=sha256(Path(__file__).with_name("response.py").read_bytes()).hexdigest())
    if setting.exists() and json.loads(setting.read_text())!=cfg:
        raise ValueError("Input signatures or settings changed")
    setting.write_text(json.dumps(cfg,indent=2)+"\n")
    y = data.y.cpu().numpy()
    t = 5 if cat=="ceed" else CUTOFF[cat]
    for seed in args.seeds:
        for f in args.folds:
            tr,te = np.flatnonzero(data.fold!=f),np.flatnonzero(data.fold==f)
            panel,w = stratify(tr,y[tr],t,24000,88243+f)
            rows = np.r_[te,panel]
            path = folder/f"f{f}_s{seed}.npz"
            if path.exists():
                with np.load(path) as z:
                    if not np.array_equal(z["idx"],rows) or int(z["n_train"])!=len(tr):
                        raise ValueError("Misaligned output file")
                continue
            print(f"fold {f} static seed {seed} n={len(tr)}",flush=True)
            sta = data.station(tr)
            reuse = args.root/"geofon_response"/"static"/path.name
            if cat=="geofon":
                original = json.loads((reuse.parent.parent/"response_config.json").read_text())
                if not all(cfg.get(k)==v for k,v in original.items()):
                    raise ValueError("Original GEOFON model configuration mismatch")
                net = ResponseModel(sta.shape[1],args.width,training_prior(y[tr]),"static")
                net.load_state_dict(torch.load(reuse.with_suffix(".pt"),weights_only=True,
                                               map_location="cpu"),strict=True)
                net.to(data.device).eval()
                with np.load(reuse) as orig:
                    if not np.array_equal(orig["idx"],te):
                        raise ValueError("Original GEOFON fold changed")
                    hist = orig["losses"]
                    # Do not replace a single held-out prediction.
                    q = np.concatenate([orig["pmf"],infer(net,data,panel,sta,args.batch).astype("f2")])
            else:
                net,hist = train(data,tr,sta,args,"static",seed)
                q = infer(net,data,rows,sta,args.batch).astype("f2")
                torch.save(net.cpu().state_dict(),path.with_suffix(".pt"))
            temp = path.with_suffix(".new.npz")
            np.savez(temp,idx=rows,n_train=len(tr),n_test=len(te),weight=w,losses=hist,pmf=q,
                     n_params=sum(p.numel() for p in net.parameters()))
            temp.replace(path)
            del net
            print("wrote",path,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("catalogue",choices=DATASETS)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--seeds",type=int,nargs="+",choices=PRIMARY,default=PRIMARY)
    p.add_argument("--folds",type=int,nargs="+",choices=range(5),default=range(5))
    p.set_defaults(width=.5,batch=1024,epochs=10,aux=.15)
    run(p.parse_args())
