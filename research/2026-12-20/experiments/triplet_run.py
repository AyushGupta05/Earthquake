"""P69. Reconstitute the nine member histograms transiently, one outer fold at a time."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bin_repair import exportable
from experiments.compact import keys,write
from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.fresh_files import names
from experiments.fresh_fit import artifact,pin,read,write as record
from experiments.fresh_score import check
from experiments.fresh_split import Assignment,BUDGETS,prepare
from experiments.ledger import context
from experiments.local_fit import PRIMARY,build
from experiments.peer import motion
from experiments.prefix_check import provider
from experiments.replay import DURATIONS,THRESHOLDS,load_models,median
from experiments.replay_identity import file_id
from experiments.station_export import raw_features
from experiments.training_panel import stratify
from experiments.triplet import FAMILIES,HOMOGENEOUS,ORDERS,Three,aggregate,fit_three,layout


ARCHIVE = (20261018,2,3)
VARIANTS = (HOMOGENEOUS,*ORDERS)


def distance_grid(tag,scale):
    # Archived GEOFON used the shorter grid even though the original model
    # comment describes 3.4. P67 does use the wider grid for its global data.
    return "3.4" if tag=="geofon" and scale!="archive" else "3.0"


def archive_roles(base,ctx,t):
    roles = []
    y,fold = ctx["y"],ctx["fold"]
    for k in range(5):
        train,test = [np.flatnonzero(p) for p in (fold!=k,fold==k)]
        ix,w = stratify(train,y[train],t,24000,88243+k)
        with np.load(base/"pricing"/f"panel{k}.npz") as f:
            np.testing.assert_array_equal(f["ix"],ix)
            np.testing.assert_array_equal(f["weight"],w)
        roles.append(Assignment(k,-1,train,ix,w,test,len(train),len(train)))
    return roles


def identity(args,ctx):
    root,study,tag,scale = args.root,args.study.resolve(),args.tag,args.scale
    base = root/tag
    point = args.fresh/scale/tag
    if scale=="archive":
        roles = archive_roles(base,ctx,THRESHOLDS[tag])
        uid = ""
    else:
        roles,_,_ = prepare(root,tag,scale)
        uid = check(point,tag,scale,roles,base)
    pins = {f:file_id(root/f) for f in names(tag)}
    version = {p:file_id(study/p) for p in ("common.py","models.py","../train_std_full.npy")}
    states = []
    if scale=="archive":
        expected = pd.read_csv(args.original/"archive_manifest.csv").set_index("relative_path")
        for h in FAMILIES:
            for j,suffix in enumerate(("","_s2","_s3")):
                rel = Path(tag)/(h+"_nll"+suffix)
                info = read(args.weights/rel/"record.json")["args"]
                if info["seed"]!=ARCHIVE[j]:
                    raise ValueError("Wrong archived initialization")
                for f in ["record.json"]+[f"fold{k}_model.pt" for k in range(5)]:
                    p = rel/f
                    digest = file_id(args.weights/p)
                    if digest!=expected.at[str(p),"sha256"]:
                        raise ValueError("The archived member has changed")
                    states.append((str(p),digest))
        pins["saved_mix"] = file_id(base/"check_prefix_extended.npz")
    else:
        if read(point/"run.json")["base_files"]!=version:
            raise ValueError("Mismatch with P67 preprocessing")
    config = dict(protocol=69,tag=tag,scale=scale,pins=pins,network_files=version,
            weights=states,from67=uid,roles=[r.describe() for r in roles],device=args.device,
            batch=args.batch,torch=str(torch.__version__),seed=ARCHIVE if scale=="archive" else PRIMARY,
            program={q:file_id(Path(__file__).with_name(q)) for q in
                     ("triplet.py","triplet_run.py","compact.py","prefix_check.py","bin_repair.py")})
    return roles,uid,pin(args.out/scale/tag,config)


def models(a,role,width,uid):
    nets,means = {},{}
    k = role.testfold
    if a.scale=="archive":
        for h in FAMILIES:
            q = load_models(a.study,a.weights/a.tag,h,width,k,a.device)
            nets.update({(h,j):v for j,v in enumerate(q)})
    else:
        here = a.fresh/a.scale/a.tag/f"fold{k}"
        budget = BUDGETS[a.scale]
        for h in FAMILIES:
            means[h],_ = artifact(here,h,uid,len(role.output()),PRIMARY)
            for j,s in enumerate(PRIMARY):
                v = build(h,width,budget.width)
                v.load_state_dict(torch.load(here/f"{h}_{s}.pt",weights_only=True,map_location="cpu"))
                nets[h,j] = v.eval().to(a.device)
    return nets,means


@torch.inference_mode()
def predict(a,role,uid,station,load,factor,work):
    """Apply each network to exactly the same station input, computing independent masses."""
    from common import amplitude_features
    jids = role.output()
    train = station[role.train]
    st = ((station-train.mean(0))/train.std(0).clamp_min(.001)).clamp(-10.,10.)
    nets,means = models(a,role,station.shape[1],uid)
    edges = torch.arange(-5,97,dtype=torch.float32,device=a.device)/10.-.05
    output = {(h,j):np.lib.format.open_memmap(work/f"{h}_{j}.npy",mode="w+",dtype="<f4",
              shape=(len(jids),3,101)) for h,j in nets}
    for start in range(0,len(jids),a.batch):
        part = slice(start,start+a.batch)
        ix = jids[part]
        static = st[ix].to(a.device)
        for j,d in enumerate(DURATIONS):
            x = torch.from_numpy(load(ix,d)).float()
            if x.shape!=(len(ix),3,100*d):
                raise ValueError("Wrong duration")
            signal = (x-x.mean(-1,keepdim=True))*factor[ix,:,None]
            # P67 prepared amplitude features on CPU before moving to the accelerator.
            if a.scale=="archive":
                signal = signal.to(a.device)
            channels = [v.to(a.device) for v in amplitude_features(signal)]
            period = torch.full((len(ix),),j,dtype=torch.long,device=a.device)
            hist = []
            for net in nets.values():
                f = net(*channels,static,period).cdf(edges)
                hist.append(exportable((f[:,1:]-f[:,:-1]).clamp_min(0),f[:,0],f[:,-1]))
            vals = torch.stack(hist).cpu().numpy()
            if not np.isfinite(vals).all() or (vals.sum(2)<=0.).any():
                raise ArithmeticError("Invalid member probabilities")
            for key,value in zip(nets,vals):
                output[key][part,j] = value
    return output,means


def extract(bank,order,part,j=None):
    sl = (part,) if j is None else (part,j)
    return np.stack([bank[key][sl] for key in layout(order)],axis=-2)


def fold_checks(role,bank,means,saved):
    """Compare seed-averaged histograms and median forecasts across implementations."""
    n = len(role.panel)
    rows = []
    for h in FAMILIES:
        ref,medians,errors = [],[],[]
        for start in range(0,len(role.output()),8192):
            part = slice(start,start+8192)
            value = np.mean([bank[h,j][part] for j in range(3)],axis=0,dtype="f4")
            medians.append(median(value))
            if h in means:
                errors.append(float(np.abs(value-means[h][part]).max()))
                ref.append(median(means[h][part]))
        q = np.concatenate(medians)
        if ref:
            gap = abs(q-np.concatenate(ref))
        elif h=="mix":
            gap = abs(q[n:]-saved[role.test])
        else:
            continue
        if not np.isfinite(gap).all():
            raise ArithmeticError("Non-finite verification result")
        rows.append(dict(fold=role.testfold,head=h,n=len(gap),
                     max_mass=max(errors) if errors else None,
                     max_action=float(gap.max()),mean_action=float(gap.mean()),
                     changed_01=int((gap>.01).sum())))
    return rows


def decisions(a,role,bank,ctx,signal,base):
    y,seq,ev = ctx["y"],ctx["seq"],ctx["ev"]
    site,station,spec,u = signal
    panel,rows = role.panel,role.test
    k,n = role.testfold,len(panel)
    labels = {}
    profiles,outputs = [],{}
    for order in VARIANTS:
        inputs = extract(bank,order,slice(n))
        meta = fit_three(a.tag,k,order,inputs,y[panel],role.weights,seq[panel],ev[panel],
                         site[panel],station[panel],spec[panel],u[panel])
        path = base/f"policy_{order}.json.gz"
        write(path,meta)
        with gzip.open(path,"rt") as f:
            op = Three.restore(json.load(f),a.tag,k,order,True)
        labels[order] = op
        for d in DURATIONS:
            first,second,rate = op.epochs[d].choice
            profiles.append(dict(fold=k,order=order,seconds=d,g=op.g,c=op.c,first=first,
                       second=second,weight=rate,policy_sha256=file_id(path),panel=n,test=len(rows)))
    for start in range(0,len(rows),8192):
        sl,part = slice(start,start+8192),slice(start+n,start+n+8192)
        ix = rows[sl]
        for j,d in enumerate(DURATIONS):
            for order,op in labels.items():
                data = extract(bank,order,part,j)
                values = op.correct(data,d,station[ix],spec[ix,j],u[ix,j],site[ix])
                if order==HOMOGENEOUS:
                    values = dict(mix=median(data.mean(1,dtype="f4")),free_corrected=values["P69"],
                                  free_graph=values["P69_graph"])
                elif order!=ORDERS[0]:
                    values = {f"{key}_{order}":values[key] for key in ("P69","pool","P69_graph")}
                for key,value in values.items():
                    if key not in outputs:
                        outputs[key] = np.full((len(rows),3),np.nan)
                    outputs[key][sl,j] = value
            for h in FAMILIES[1:]:
                if h not in outputs:
                    outputs[h] = np.full((len(rows),3),np.nan)
                q = np.mean([bank[h,s][part,j] for s in range(3)],axis=0,dtype="f4")
                outputs[h][sl,j] = median(q)
    if any(not np.isfinite(x).all() for x in outputs.values()):
        raise ArithmeticError("Some predictions missing")
    return profiles,outputs


def keep_primary(base,bank,n):
    """Retain just the main pooled histogram and the two end-member medians for later audits."""
    x = np.lib.format.open_memmap(base/"pooled.npy",mode="w+",dtype="<f4",shape=(n,3,101))
    r,e = np.empty((2,n,3),"f4")
    for i in range(0,n,8192):
        part = slice(i,i+8192)
        for j in range(3):
            p,a,b = aggregate(extract(bank,ORDERS[0],part,j))
            x[part,j],r[part,j],e[part,j] = p,a,b
    x.flush()
    save(base,"members",r=r,e=e)


def run(a):
    study = a.study.resolve()
    sys.path.insert(0,str(study))
    tag,base = a.tag,a.root/a.tag
    os.environ["TAILWORK_MAXLOGR"] = distance_grid(tag,a.scale)
    os.environ["TAILWORK_MAXMAG"] = "9.5"
    ctx = context(tag,a.root)
    roles,uid,rid = identity(a,ctx)
    target = a.out/a.scale/tag
    spec,station = study_sample(tag,a.root,ctx)
    u,_ = motion(base,len(station))
    z = raw_features(base)
    load = provider(base,tag,study,False)
    with np.load(base/"meta.npz") as f:
        site = keys(ctx["station"],f["family"])
        factor = torch.from_numpy(f["phys_factor"].astype("f4"))
    saved = None
    if a.scale=="archive":
        with np.load(base/"check_prefix_extended.npz") as data:
            saved = data["mix"]
    for k in a.folds:
        folder = target/f"fold{k}"
        folder.mkdir(parents=True,exist_ok=True)
        stamp = folder/"summary.json"
        if stamp.is_file():
            verify(folder,rid,k)
            print(tag,k,"checked",flush=True)
            continue
        t0 = time.monotonic()
        print(tag,a.scale,k,"start",flush=True)
        role = roles[k]
        with TemporaryDirectory(dir=folder) as tmp:
            bank,means = predict(a,role,uid,z,load,factor,Path(tmp))
            checks = fold_checks(role,bank,means,saved)
            print(tag,k,"members",round(time.monotonic()-t0,2),checks,flush=True)
            profiles,out = decisions(a,role,bank,ctx,(site,station,spec,u),folder)
            keep_primary(folder,bank,len(role.output()))
            del bank
        save(folder,"test",**out)
        files = {p:file_id(folder/p) for p in ("pooled.npy","members.npz","test.npz")}
        record(stamp,dict(run=rid,fold=k,files=files,checks=checks,profiles=profiles))
        print(tag,k,"done",round(time.monotonic()-t0,2),flush=True)


def verify(folder,rid,k):
    info = read(folder/"summary.json")
    if (info["run"]!=rid or info["fold"]!=k or set(info["files"])!={"pooled.npy","members.npz","test.npz"}
            or any(v!=file_id(folder/p) for p,v in info["files"].items())):
        raise ValueError("Unexpected triplet output")
    for row in info["profiles"]:
        if file_id(folder/f"policy_{row['order']}.json.gz")!=row["policy_sha256"]:
            raise ValueError("Unexpected policy file")
    return info


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("tag",choices=tuple(THRESHOLDS))
    parser.add_argument("--scale",choices=("archive","pilot","full"),required=True)
    parser.add_argument("--root",type=Path,default=Path(".cache"))
    parser.add_argument("--out",type=Path,default=Path(".cache/three"))
    parser.add_argument("--fresh",type=Path,default=Path(".cache/fresh"))
    parser.add_argument("--original",type=Path,default=Path("results"))
    parser.add_argument("--weights",type=Path,default=os.getenv("EEW_WEIGHTS","checkpoints_backup"))
    parser.add_argument("--folds",nargs="+",type=int,choices=range(5),default=list(range(5)))
    parser.add_argument("--device",choices=("cpu","cuda","mps"),default="cpu")
    parser.add_argument("--batch",type=int,default=1024)
    args = parser.parse_args()
    if len(set(args.folds))!=len(args.folds) or args.batch<=0:
        parser.error("Use distinct folds and a positive batch size")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args)
