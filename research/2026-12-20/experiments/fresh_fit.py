"""P67. Run a three-way study locally or with dedicated compute, one catalogue per process."""
import argparse
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.fresh_split import BUDGETS,prepare,source_id
from experiments.local_fit import Data,build,implementation,infer,train
from experiments.replay import THRESHOLDS
from experiments.replay_identity import file_id
from experiments.screen import HEADS


def canonical(d):
    return json.dumps(d,sort_keys=True,allow_nan=False,separators=(",",":"))


def token(d):
    return sha256(canonical(d).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path,obj):
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+"\n")
    tmp.replace(path)


def pin(folder,config):
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/"run.json"
    if path.is_file():
        if token(read(path))!=token(config):
            raise ValueError("Inputs, split, device or implementation changed. Use a fresh output directory.")
    else:
        if any(folder.glob("fold*")):
            raise ValueError("Cannot authenticate an earlier run")
        write(path,config)
    return token(config)


def artifact(folder,label,uid,n,seeds):
    """Load only complete, matching, hash-checked ensembles under this fold."""
    info = read(folder/(label+".json"))
    name = folder/(label+".npy")
    if (info["run"]!=uid or info["label"]!=label or info["sha256"]!=file_id(name)
            or tuple(info["seeds"])!=tuple(seeds)):
        raise ValueError("Unexpected model identity or posterior digest")
    head = "mix" if label=="free15" else label
    k = int(folder.name.removeprefix("fold"))
    for s in seeds:
        run = info["models"][str(s)]
        if (run["token"]!=token([uid,k,head,s])
                or run["sha256"]!=file_id(folder/f"{head}_{s}.pt")):
            raise ValueError("Changed ensemble checkpoint")
    x = np.load(name,mmap_mode="r")
    if x.dtype!=np.float32 or x.shape!=(n,3,101):
        raise ValueError("Incomplete fresh posterior output")
    return x,info


class Batches:
    """Leave waveform tensors in system memory when requested to conserve VRAM."""
    def __init__(self,data,device):
        self.data = data
        self.device = torch.device(device)
        self.on_host = data.y.device.type=="cpu" and self.device.type!="cpu"
        self.y,self.rb,self.valid = (x.to(self.device) for x in (data.y,data.rb,data.valid))

    def batch(self,ix,j,sta):
        keys = ix.cpu() if self.on_host else ix
        x = self.data.batch(keys,j,sta)
        return tuple(v.to(self.device) for v in x) if self.on_host else x


def model(folder,head,seed,data,sta,role,budget,uid):
    path = folder/f"{head}_{seed}.pt"
    stamp = token([uid,role.testfold,head,seed])
    info_path = path.with_suffix(".json")
    if info_path.exists():
        info = read(info_path)
        if info["token"]!=stamp or info["sha256"]!=file_id(path):
            raise ValueError("Model does not match the run manifest")
        net = build(head,sta.shape[1],budget.width)
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        return net.eval().to(data.device),info
    print("fit",role.testfold,head,seed,len(role.train),flush=True)
    net,history = train(data,head,seed,role.train,sta,budget.epochs,budget.batch,budget.width)
    tmp = path.with_suffix(".pt.part")
    state = {k:v.detach().cpu() for k,v in net.state_dict().items()}
    torch.save(state,tmp)
    tmp.replace(path)
    info = dict(token=stamp,losses=history,parameters=sum(v.numel() for v in net.parameters()),
                sha256=file_id(path))
    write(info_path,info)
    return net,info


def ensemble(folder,uid,data,sta,role,budget,head):
    start = time.monotonic()
    homogeneous = head=="free15"
    seeds = budget.seeds+budget.more if homogeneous else budget.seeds
    idx = role.output()
    log = folder/(head+".json")
    if log.is_file():
        artifact(folder,head,uid,len(idx),seeds)
        print("checked",role.testfold,head,flush=True)
        return
    history = {}
    tmp = folder/(head+".pending.npy")
    values = np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float32,shape=(len(idx),3,101))
    if homogeneous:
        previous,summary = artifact(folder,"mix",uid,len(idx),budget.seeds)
        # Combine the same three networks and twelve additional independent
        # fits. Each of the fifteen has equal weight up to float32 roundoff.
        np.multiply(previous,len(budget.seeds),out=values)
        history.update(summary["models"])
    else:
        values.fill(0.)
    for seed in (budget.more if homogeneous else seeds):
        net,info = model(folder,"mix" if homogeneous else head,seed,data,sta,role,budget,uid)
        history[str(seed)] = info
        for i in range(0,len(idx),32768):
            sl = slice(i,i+32768)
            values[sl] += infer(net,data,idx[sl],sta,budget.batch)
        del net
    values /= len(seeds)
    values.flush()
    del values
    final = folder/(head+".npy")
    tmp.replace(final)
    write(log,dict(run=uid,label=head,seeds=seeds,models=history,sha256=file_id(final)))
    print("ready",role.testfold,head,round(time.monotonic()-start,2),flush=True)


def run(args):
    tag = args.tag
    base = args.root/tag
    budget = BUDGETS[args.scale]
    study = args.study.resolve()
    sys.path.insert(0,str(study))
    os.environ["TAILWORK_MAXLOGR"] = "3.4" if tag=="geofon" else "3.0"
    os.environ["TAILWORK_MAXMAG"] = "9.5"
    roles,_,_ = prepare(args.root,tag,args.scale)
    print("preparing",tag,args.scale,args.device,"cpu inputs" if args.host else "resident",flush=True)
    # Data's convenience training panels are unused. All roles, including
    # Chile's M6 calibration set and station normalization, come from prepare.
    source = Data(base,study,tag,"cpu" if args.host else args.device)
    data = Batches(source,args.device)
    code = {f:file_id(Path(__file__).with_name(f)) for f in
            ("fresh_fit.py","fresh_split.py","prefix_check.py","local_fit.py","bin_repair.py")}
    config = dict(protocol=67,tag=tag,scale=args.scale,budget=asdict(budget),
                  assignment=[x.describe() for x in roles],device=str(data.device),host=args.host,
                  source=source_id(base),inputs=source.signature,code=code,
                  implementation=implementation(data.device),distance=os.environ["TAILWORK_MAXLOGR"],
                  base_files={k:file_id(study/k) for k in ("common.py","models.py","../train_std_full.npy")})
    out = args.out/args.scale/tag
    uid = pin(out,config)
    labels = [*HEADS] if args.phase!="free" else []
    if args.phase!="primary":
        labels.append("free15")
    for k in args.folds:
        role = roles[k]
        sta = source.station(role.train)
        folder = out/f"fold{k}"
        folder.mkdir(exist_ok=True)
        for name in labels:
            ensemble(folder,uid,data,sta,role,budget,name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("tag",choices=tuple(THRESHOLDS))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--out",type=Path,default=Path(".cache/fresh"))
    p.add_argument("--scale",choices=tuple(BUDGETS),required=True)
    p.add_argument("--device",default="cpu",choices=("mps","cpu","cuda"))
    p.add_argument("--phase",choices=("primary","free","both"),default="both")
    p.add_argument("--host",action="store_true")
    p.add_argument("--folds",type=int,nargs="+",choices=range(5),default=list(range(5)))
    p.add_argument("--threads",type=int,default=2)
    args = p.parse_args()
    if args.threads<1 or len(set(args.folds))!=len(args.folds):
        p.error("Use distinct folds and a positive CPU thread count")
    torch.set_num_threads(args.threads)
    folder = args.out/args.scale/args.tag
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/".writing").open("a") as lock,threadpool_limits(limits=args.threads):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)


if __name__=="__main__":
    main()
