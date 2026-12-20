"""P37. Evaluate the same damped correction across waveform catalogues."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.centered_audit import sample_data
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.gain_audit import halves
from experiments.head_panel import read_heads
from experiments.ledger import context,record
from experiments.local_direction import fit,summaries
from experiments.replay import DURATIONS,median
from experiments.screen import read,HEADS


def predict_basis(heads,ix,j,st,spectrum,motion,t,source):
    tables={k:heads[k][ix,j] for k in HEADS}
    p=np.mean(list(tables.values()),axis=0,dtype=float)
    r=median(tables["mix"]).astype(float)
    return (summaries(p,r,t,st[source],spectrum[source,j],motion[source,j],tables),
            tables["mix"],r)


def measure(tag,ctx,points,folder,dest,stage):
    suffix="" if stage=="archive" else "_"+stage
    ref,pool=points["mix"],points.pop("pool")
    if not np.isfinite(pool).all():
        raise ValueError("Missing pooled forecasts")
    y,high=ctx["y"],ctx["high"]
    rows=[]
    for key,z in points.items():
        if key=="mix":
            continue
        if not np.isfinite(z).all() or z.shape!=ref.shape:
            raise ValueError("Missing forecasts for "+key)
        for j,d in enumerate(DURATIONS[:z.shape[1]]):
            row=record(tag,key,d,z[:,j],ref[:,j],ctx)
            delta=abs(z[:,j]-y)-abs(pool[:,j]-y)
            mean,tail=delta.mean(),delta[high].mean()
            step=z[:,j]-pool[:,j]
            derivative=np.where(pool[:,j]==y,abs(step),np.sign(pool[:,j]-y)*step)
            if (derivative>delta+1.e-9).any():
                raise ArithmeticError("Invalid directional derivative")
            passed=mean<=0. and tail<0.
            row.update(models=3 if key=="P37_three" else 15,d_pool_MAE=mean,d_pool_tail=tail,
                       pool_pass=passed,joint_pass=passed and row["point_pass"],
                       slope_mean=derivative.mean(),slope_high=derivative[high].mean(),
                       auxiliary=key=="P37_split")
            rows.append(row)
    save(folder,"localdir"+suffix,**points)
    a=pd.DataFrame(rows)
    a.to_csv(dest/f"ledger_{tag}_localdir{suffix}.csv",index=False,float_format="%.16g")
    print(tag,stage,a.groupby("method").agg(passed=("point_pass","sum"),pool=("pool_pass","sum"),
           joint=("joint_pass","sum"),mean=("pct_all","mean"),high=("pct_high","mean"),
           alt_mean=("d_pool_MAE","mean"),alt_high=("d_pool_tail","mean")).round(6).to_string(),
           flush=True)


def run(tag,root,dest,stages):
    if "archive" not in stages or len(stages)!=len(set(stages)):
        raise ValueError("Include original predictions exactly once")
    folder=root/tag
    ctx=context(tag,root)
    t=CUTOFF[tag]
    st,signals,points=sample_data(tag,ctx,root,stages)
    _,_,spec,u=signals["archive"]
    y,fold,seq=(ctx[k] for k in ("y","fold","seq"))
    heads=read(folder)
    records=[]
    for k in range(5):
        te=np.flatnonzero(fold==k)
        panel,tr,w=read_heads(folder,k,tag.endswith("_local"))
        if np.intersect1d(seq[te],seq[tr]).size:
            raise ArithmeticError("Overlapping training and test sequences")
        rotations=list(halves(k,seq[te],y[te],t))
        if rotations:
            np.testing.assert_array_equal(np.sort(np.concatenate([a[2] for a in rotations])),
                                          np.arange(len(te)))
        for j,d in enumerate(DURATIONS):
            def log(stats,subset=-1):
                records.extend(dict(catalogue=tag,fold=k,seconds=d,side=subset,**q) for q in stats)
            x,r0,r=predict_basis(panel,slice(None),j,st,spec,u,t,tr)
            model,notes=fit(x,y[tr],w)
            log(notes)
            restricted=summaries(r0,r,t,st[tr],spec[tr,j],u[tr,j])
            single,notes=fit(restricted,y[tr],w,"three")
            log(notes)
            plans={}
            assignment=np.full(len(te),-1)
            for label,(work,weight,take) in enumerate(rotations):
                part=te[work]
                cal,_,_=predict_basis(heads,part,j,st,spec,u,t,part)
                plans[label],extra=fit(cal,y[part],weight,"split")
                assignment[take]=label
                log(extra,label)
            for stage,table in points.items():
                if j>=table["mix"].shape[1]:
                    continue
                pool,free,z,motion=signals[stage]
                for start in range(0,len(te),8192):
                    sl=slice(start,start+8192)
                    test=te[sl]
                    r=table["mix"][test,j]
                    if stage=="archive":
                        active,q,check=predict_basis(heads,test,j,st,z,motion,t,test)
                        np.testing.assert_array_equal(r,check)
                    else:
                        q=free[test,j]
                        active=summaries(pool(test,j),r,t,st[test],z[test,j],motion[test,j])
                    out=model.predict(active)
                    out.update(single.predict(summaries(q,r,t,st[test],z[test,j],motion[test,j])))
                    table["pool"][test,j]=active.p
                    if stage=="archive":
                        result=active.p.copy()
                        for label,policy in plans.items():
                            take=assignment[sl]==label
                            if take.any():
                                result[take]=policy.predict(active.subset(take))["P37_split"]
                        out["P37_split"]=result
                    for key,value in out.items():
                        if key not in table:
                            table[key]=np.full(table["mix"].shape,np.nan)
                        table[key][test,j]=value
            print(tag,"local direction",k,d,flush=True)
    pd.DataFrame(records).to_csv(dest/f"localdir_{tag}_fit.csv",index=False)
    for stage,values in points.items():
        measure(tag,ctx,values,folder,dest,stage)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",choices=("archive","prefix","trigger"),nargs="+",default=["archive"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a=p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
