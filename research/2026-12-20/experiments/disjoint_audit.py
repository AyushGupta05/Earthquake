"""P48. Strict earthquake inputs with an independent calibration fold."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.decision import CUTOFF
from experiments.disjoint import BOOST,MODES,bank,booster,calibrate,split
from experiments.ledger import context,record
from experiments.peer import motion
from experiments.replay import DURATIONS
from experiments.revision_core import Revision


TAGS = ("geofon","chile","instance","cwa","stead","ceed_local")
METHODS = [*BOOST,"ET1","ET_mean","ET4","ET16","best_mean","best_joint",*MODES,"refit"]


def fingerprint(tag,k,j,t,arrays):
    h = sha256(repr((tag,k,j,t)).encode())
    for script in ("disjoint.py","disjoint_audit.py"):
        h.update(Path(__file__).with_name(script).read_bytes())
    for v in arrays:
        h.update(repr((v.shape,v.dtype)).encode())
        h.update(np.ascontiguousarray(v).view("u1"))
    return h.hexdigest()


def one(tag,root,dest):
    src = tag.split("_")[0]
    folder = root/tag/"disjoint"
    folder.mkdir(parents=True,exist_ok=True)
    ctx = context(tag,root)
    spec,st = study_sample(tag,root,ctx)
    sensor,_ = motion(root/src,len(st))
    t,y = CUTOFF[tag],ctx["y"]
    start = monotonic()
    for k in range(5):
        tr,w,va,v,te = split(ctx,t,k)
        keys = np.r_[va,te]
        refit = np.r_[tr,va]
        n,ev = ctx["n"][va],ctx["ev"][va]
        record_id = dict(catalogue=tag,fold=k)
        for label,ids in (("fit",tr),("cal",va),("eval",te)):
            record_id[label+"_rows"] = len(ids)
            record_id[label+"_seq"] = len(np.unique(ctx["seq"][ids]))
            if label!="eval":
                record_id[label+"_high"] = int((y[ids]>=t).sum())
        for j,d in enumerate(DURATIONS):
            def stack(ids):
                vals = np.column_stack((st[ids],spec[ids,j],sensor[ids,j])).astype("f4")
                if not np.isfinite(vals).all():
                    raise ValueError("Missing prefix feature")
                return vals
            x,xt = stack(tr),stack(keys)
            signature = fingerprint(tag,k,j,t,(tr,va,te,x,xt,y[tr],w,y[va],v,n,ev))
            stem = f"f{k}_s{d}"
            file = folder/(stem+".npz")
            log = folder/(stem+".csv")
            if file.exists() and log.exists():
                with np.load(file) as cached:
                    if signature!=cached["signature"].item():
                        raise ValueError("Changed tree experiment inputs")
                continue
            choices = bank(x,y[tr],w,xt,t,13291+37*k+j)
            forecasts,info = calibrate(choices[:len(va)],y[va],t,v,n,ev,choices[len(va):])
            forecasts["refit"] = booster(np.vstack((x,xt[:len(va)])),y[refit],np.r_[w,v],
                                         xt[len(va):],t,BOOST["reference"])
            if set(forecasts)!=set(METHODS):
                raise ValueError("Unexpected disjoint choices")
            pd.DataFrame([dict(**record_id,seconds=d,signature=signature,**r) for r in info]
                         ).to_csv(log,index=False)
            save(folder,stem,signature=signature,ids=te,**forecasts)
            print(tag,"independent",k,d,round(monotonic()-start,2),flush=True)
    score(tag,ctx,folder,dest)


def score(tag,ctx,folder,dest):
    y,t,high = ctx["y"],CUTOFF[tag],ctx["high"]
    records,logs = [],[]
    for j,d in enumerate(DURATIONS):
        forecasts = {k:np.full(len(y),np.nan) for k in METHODS}
        for k in range(5):
            stem = f"f{k}_s{d}"
            frame = pd.read_csv(folder/(stem+".csv"))
            logs.append(frame)
            with np.load(folder/(stem+".npz")) as cache:
                if (set(frame.signature)!={cache["signature"].item()} or len(frame)!=len(MODES)
                    or set(frame.method)!=set(MODES)):
                    raise ValueError("Missing policy information")
                ids = cache["ids"]
                np.testing.assert_array_equal(ids,np.flatnonzero(ctx["fold"]==k))
                for name,value in forecasts.items():
                    z = cache[name]
                    if not np.isfinite(z).all() or z.shape!=ids.shape:
                        raise ValueError("Malformed estimates")
                    value[ids] = z
        r = forecasts["reference"]
        stressed = {}
        for radius in (0.,.025):
            law = Revision(y,ctx["ev"],np.ones(len(y)),ctx["n"],t,radius)
            for key,z in forecasts.items():
                if key=="reference":
                    continue
                v = law.evaluate(z,r)
                entry = stressed.setdefault(key,{})
                prefix = "nominal" if not radius else "revised"
                entry[prefix+"_all"],entry[prefix+"_high"],entry[prefix+"_any"] = v.value
                entry[prefix+"_cutoff"] = v.cutoff[2]
                entry[prefix+"_robust"] = bool(v.value[2]<=1.e-11 and v.value[1]<-1.e-11)
        for key,z in forecasts.items():
            if key=="reference":
                continue
            row = record(tag,key,d,z,r,ctx)
            row.update(name=key,historical=False,models=0,backbone="trees",
                       reference="absolute_error",**stressed[key])
            delta = abs(z-y)-abs(forecasts["refit"]-y)
            a,h = delta.mean(),delta[high].mean()
            row.update(d_refit_MAE=a,d_refit_tail=h,refit_pass=a<=0. and h<0.)
            np.testing.assert_allclose([row["worst_all"],row["worst_high"]],
                       [row["nominal_all"],row["nominal_high"]],atol=1.e-9,rtol=0.)
            records.append(row)
        print(tag,"checked independent",d,flush=True)
    pd.concat(logs,ignore_index=True).to_csv(dest/f"disjoint_{tag}_fits.csv",index=False)
    df = pd.DataFrame(records)
    df.to_csv(dest/f"disjoint_{tag}_scores.csv",index=False,float_format="%.16g")
    print(tag,df.groupby("method").agg(point=("point_pass","sum"),refit=("refit_pass","sum"),
          mean=("pct_all","mean"),high=("pct_high","mean"),no_revision=("nominal_robust","sum"),
          revised=("revised_robust","sum")).round(5).to_string(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=TAGS)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            one(tag,a.root,a.dest)
