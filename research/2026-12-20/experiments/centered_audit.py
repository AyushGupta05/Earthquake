"""P35. Compare the same centered correction on one and five forecast families."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.centered import train
from experiments.cost_audit import save
from experiments.coverage_audit import study_sample,load
from experiments.decision import CUTOFF
from experiments.ledger import context,record
from experiments.peer import motion,NAMES_OUT,SUPPORTED
from experiments.projection import UniformBins
from experiments.replay import DURATIONS,median
from experiments.single_audit import panel


def sample_data(tag,ctx,root,stages):
    folder = root/tag
    src = tag.split("_")[0]
    spec,st = study_sample(tag,root,ctx)
    n = len(spec)
    regular,_ = motion(root/src,n)
    signals,points = {},{}
    for stage in stages:
        pooled,ref,features = load(tag,root,stage,st,n,spec)
        u = motion(root/src,n,True)[0] if stage=="trigger" else regular
        key = "mix_identity" if stage=="archive" else "check_mix_"+stage
        free = np.load(folder/(key+".npy"),mmap_mode="r")
        np.testing.assert_array_equal(median(free),ref)
        if features.shape[:2]!=ref.shape or u.shape[:2]!=ref.shape:
            raise ValueError("Misaligned prefix signals")
        signals[stage] = (pooled,free,features,u)
        points[stage] = dict(mix=ref,pool=np.full(ref.shape,np.nan))
    return st,signals,points


def peers(root,src,k,d,cal,w,te):
    if src not in SUPPORTED:
        return None,None
    with np.load(root/src/"peer"/f"f{k}_s{d}.npz") as archive:
        np.testing.assert_array_equal(archive["cal"],cal)
        np.testing.assert_array_equal(archive["test"],te)
        np.testing.assert_array_equal(archive["weights"],w)
        if tuple(archive["names"])!=NAMES_OUT:
            raise ValueError("Peer features are in a different order")
        return archive["train"],archive["held"]


def score(tag,folder,dest,stage,ctx,actions):
    suffix = "" if stage=="archive" else "_"+stage
    y,high = ctx["y"],ctx["high"]
    pool = actions.pop("pool")
    ref = actions["mix"]
    if not np.isfinite(pool).all():
        raise ValueError("Missing unaltered estimates")
    rows = []
    for name,z in actions.items():
        if name=="mix":
            continue
        if not np.isfinite(z).all() or z.shape!=ref.shape:
            raise ValueError("Incomplete actions "+name)
        for j,d in enumerate(DURATIONS[:ref.shape[1]]):
            row = record(tag,name,d,z[:,j],ref[:,j],ctx)
            delta = abs(z[:,j]-y)-abs(pool[:,j]-y)
            mean,tail = delta.mean(),delta[high].mean()
            passed = mean<=0. and tail<0.
            row.update(models=3 if name=="P35_three" else 15,d_pool_MAE=mean,d_pool_tail=tail,
                       pool_pass=passed,joint_pass=passed and row["point_pass"])
            rows.append(row)
    save(folder,"centered"+suffix,**actions)
    data = pd.DataFrame(rows)
    data.to_csv(dest/f"ledger_{tag}_centered{suffix}.csv",index=False,float_format="%.16g")
    print(tag,stage,data.groupby("method").agg(passed=("point_pass","sum"),
            mean=("pct_all","mean"),high=("pct_high","mean"),pool=("pool_pass","sum"),
            joint=("joint_pass","sum"),d_mean=("d_pool_MAE","mean"),
            d_high=("d_pool_tail","mean")).round(6).to_string(),flush=True)


def run(tag,root,dest,stages):
    if not stages or len(set(stages))!=len(stages) or "archive" not in stages:
        raise ValueError("Provide base waveform input")
    src = tag.split("_")[0]
    ctx = context(tag,root)
    t = CUTOFF[tag]
    folder = root/tag
    st,signals,points = sample_data(tag,ctx,root,stages)
    _,_,z,u = signals["archive"]
    fold,y,seq,counts = (ctx[key] for key in ("fold","y","seq","n"))
    records = []
    for k in range(5):
        te = np.flatnonzero(fold==k)
        tr,w,ref,free = panel(folder,k,fold,tag.endswith("_local"))
        with np.load(folder/"pricing"/f"panel{k}.npz") as data:
            p = data["p"]
        if np.intersect1d(seq[tr],seq[te]).size:
            raise ValueError("Overlapping sequences")
        for j,d in enumerate(DURATIONS):
            qa,qb = peers(root,src,k,d,tr,w,te)
            models = []
            for single,values in ((False,p),(True,free)):
                model,stats = train(UniformBins(values[:,j]),ref[:,j],t,z[tr,j],st[tr],u[tr,j],
                         qa,y[tr],w,seq[tr],counts[tr],single)
                models.append(model)
                records.extend(dict(catalogue=tag,seconds=d,fold=k,**r) for r in stats)
            for stage,table in points.items():
                if j>=table["mix"].shape[1]:
                    continue
                get,original,spectrum,motion_features = signals[stage]
                for start in range(0,len(te),8192):
                    sl = slice(start,start+8192)
                    ids = te[sl]
                    r = table["mix"][ids,j]
                    peer = qb[sl] if qb is not None else None
                    for model in models:
                        f = UniformBins(original[ids,j] if model.single else get(ids,j))
                        if not model.single:
                            table["pool"][ids,j] = f.quantile(.5)
                        values = model.predict(f,r,spectrum[ids,j],st[ids],
                                               motion_features[ids,j],peer)
                        for name,a in values.items():
                            if name not in table:
                                table[name] = np.full(table["mix"].shape,np.nan)
                            table[name][ids,j] = a
            print(tag,"centered",k,d,flush=True)
    pd.DataFrame(records).to_csv(dest/f"centered_{tag}_fit.csv",index=False)
    for stage,actions in points.items():
        score(tag,folder,dest,stage,ctx,actions)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",choices=("archive","prefix","trigger"),nargs="+",default=["archive"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
