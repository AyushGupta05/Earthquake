"""Export read-only station decision bundles and compare with held-out predictions."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from experiments.coverage_audit import study_sample
from experiments.coverage_tilt import learn as learn_cover
from experiments.decision import CUTOFF
from experiments.head_panel import read_heads
from experiments.ledger import context
from experiments.local_direction import summaries,fit as local_fit
from experiments.menu_projection import train as train_trees
from experiments.peer import motion
from experiments.price_audit import calibration
from experiments.probe import design,fit
from experiments.projection import UniformBins
from experiments.quantile_rule import calibration as quantiles
from experiments.replay import DURATIONS
from experiments.screen import HEADS,read
from experiments.site_diffusion import reversible,mapping
from experiments.spectral import NAMES as SPECTRAL
from experiments.station_policy import FieldRules,filename,site_name
from experiments.station_trees import pack
from experiments.surplus_rule import bands
from experiments.uncross_plan import train as plan
from experiments.weak_motion import NAMES as MOTION


COEFFICIENTS={"stops":["P32","P32_open","P32_light"],"revision":["P41","P41_open","P41_row"]}
TESTS={"surplus":["P18"],"probe":["P15"],"tilt":["P19_min"],**COEFFICIENTS,
       "uncross":["P36","P36_mean","P36_raw","P36_binary","P36_binary_mean"],
       "localdir":["P37_sensor","P37_three"],"resolution":["P42"],
       "site":["P43","P43_label","P43_both","P43_three","P43_three_label","P43_three_both",
               "P43_three_base"]}


def encode(o):
    if isinstance(o,np.ndarray):
        return o.tolist()
    if isinstance(o,np.generic):
        return o.item()
    raise TypeError(type(o))


def load_coefficients(tag,dest):
    result={}
    for source,keys in COEFFICIENTS.items():
        x=pd.read_csv(dest/f"{source}_{tag}_coefficients.csv",float_precision="round_trip")
        if source=="revision":
            x=x[x.part==-1]
        q=x[x.method.isin(keys)&(x.catalogue==tag)].set_index(
                                ["fold","seconds","method"],verify_integrity=True)
        if len(q)!=15*len(keys):
            raise ValueError("Missing deterministic mixture")
        for (k,d,name),row in q.iterrows():
            weights=row[[f"x{i}" for i in range(27)]].to_numpy(float)
            result.setdefault((k,d),{})[name]=("open" if name.endswith("_open") else "two",weights)
    return result


def local(tag,views,y,w,event,station,family,three):
    key="P37_three" if three else "P37_sensor"
    estimates,stats=local_fit(views,y,w,"three" if three else "main")
    rule=estimates.rules[key]
    info=next(v for v in stats if v["method"]==key)
    names=[site_name(s,f) for s,f in zip(station,family)]
    sites,index=np.unique(names,return_inverse=True)
    p=views.p
    u=reversible(event,p,w/w.mean())
    v=(y-p).clip(-.35,.35)
    return dict(loc=rule.loc,scale=rule.scale,weights=rule.weights,grid=estimates.rounding,
        mean=info["mean"],high=info["high"],sites=sites,
        reversible=mapping(index,w,u).offset,supervised=mapping(index,w,v).offset)


def export_one(tag,folder,dest,ctx,static,spec,u,family,coefficients,k):
    t=CUTOFF[tag]
    y=ctx["y"]
    train=ctx["fold"]!=k
    cover=learn_cover(y[train],ctx["n"][train])
    heads,tr,w=read_heads(folder,k,tag.endswith("_local"))
    if not train[tr].all():
        raise ArithmeticError("Evaluation rows in training inputs")
    with np.load(folder/"pricing"/f"panel{k}.npz") as a:
        p,r=a["p"],a["r"]
        np.testing.assert_array_equal(tr,a["ix"])
    package=dict(version=1,catalogue=tag,fold=k,t=t,station_width=static.shape[1],
        spectrum=SPECTRAL,motion=MOTION,heads=HEADS,seconds={})
    for j,sec in enumerate(DURATIONS):
        f=UniformBins(p[:,j])
        ref=r[:,j]
        features=design(f,ref,t,spec[tr,j],static[tr])
        probe=fit(f,ref,t,features,y[tr],w,"P15")
        h=probe.predict(f,features)[0]
        teacher=quantiles(h,ref,t).solve(w)[0]
        signed=bands(h,ref,t,teacher).pieces(4.).solve(w)[0]
        trees=train_trees(f,features["P15"],t,y[tr],w)
        source=calibration(folder/"prices",f"f{k}_s{sec}",ctx,t,k)
        np.testing.assert_array_equal(ref,source[2])
        np.testing.assert_array_equal(w,source[4])
        np.testing.assert_array_equal(y[tr],source[5])
        policy=plan(*source)[0]
        full={name:heads[name][:,j] for name in HEADS}
        avg=np.mean(list(full.values()),axis=0,dtype=float)
        args=(tag,y[tr],w,ctx["ev"][tr],ctx["station"][tr],family[tr])
        def make(x,three):
            views=summaries(x,ref.astype(float),t,static[tr],spec[tr,j],u[tr,j],None if three else full)
            return local(args[0],views,*args[1:],three)
        package["seconds"][str(sec)]=dict(probe=pack(probe.tree),trees=[pack(m) for m in trees.models],
                teacher=asdict(teacher),signed=asdict(signed),tilt=cover.universal,
                weights=policy.envelope.weights,edge=policy.envelope.edge,
                gates={name:a.weights for name,a in policy.gates.items()},select=policy.rules,
                linear=coefficients[k,sec],pooled=make(avg,False),free=make(full["mix"],True))
        print(tag,"pack",k,sec,flush=True)
    path=filename(dest,tag,k)
    tmp=path.with_name(path.name+".part")
    text=json.dumps(package,default=encode,allow_nan=False,separators=(",",":")).encode()
    tmp.write_bytes(gzip.compress(text,compresslevel=5,mtime=0))
    tmp.replace(path)
    return path


def validate(tag,root,dest,ctx,static,spec,u,family,step):
    """Compare on every historical held-out posterior at step 1."""
    folder=root/tag
    heads=read(folder)
    expected={}
    for source,keys in TESTS.items():
        with np.load(folder/(source+".npz")) as z:
            expected.update({name:z[name] for name in keys})
            if "mix" in z:
                if "mix" not in expected:
                    expected["mix"]=z["mix"]
                else:
                    np.testing.assert_array_equal(expected["mix"],z["mix"])
    rows=[]
    for k in range(5):
        path=filename(dest,tag,k)
        portable=FieldRules(path,tag,k)
        fast=FieldRules(path,tag,k,True)
        test=np.flatnonzero(ctx["fold"]==k)[::step]
        for j,d in enumerate(DURATIONS):
            error={name:0. for name in expected}
            plain=0.
            for start in range(0,len(test),4096):
                ix=test[start:start+4096]
                sites=[site_name(a,b) for a,b in zip(ctx["station"][ix],family[ix])]
                def score(rule,n):
                    i=ix[:n]
                    return rule.correct({key:head[i,j] for key,head in heads.items()},d,
                                        static[i],spec[i,j],u[i,j],sites[:n])
                out=score(fast,len(ix))
                if start==0:
                    small=score(portable,4)
                    plain=max(abs(v-out[key][:len(v)]).max() for key,v in small.items())
                for name,v in expected.items():
                    error[name]=max(error[name],abs(v[ix,j]-out[name]).max())
            if max(plain,max(error.values()))>2.e-8:
                raise ArithmeticError((tag,k,d,plain,{a:b for a,b in error.items() if b>2.e-8}))
            rows.append(dict(catalogue=tag,fold=k,seconds=d,rows=len(test),stride=step,
                        plain=plain,**error))
        print(tag,"verified decisions",k,len(test),flush=True)
    suffix="_sample" if step!=1 else ""
    frame=pd.DataFrame(rows)
    frame.to_csv(dest/f"decisions_{tag}{suffix}_check.csv",index=False)


def run(tag,root,dest,step,mode):
    src=tag.split("_")[0]
    folder=root/tag
    ctx=context(tag,root)
    spec,static=study_sample(tag,root,ctx)
    u,flags=motion(root/src,len(static))
    with np.load(root/src/"meta.npz") as data:
        family=data["family"]
    if mode!="check":
        coefficients=load_coefficients(tag,dest)
        manifest=[]
        for k in range(5):
            path=export_one(tag,folder,dest,ctx,static,spec,u,family,coefficients,k)
            manifest.append(dict(fold=k,file=path.name,size=path.stat().st_size,
                                    sha256=sha256(path.read_bytes()).hexdigest()))
        pd.DataFrame(manifest).to_csv(dest/f"decisions_{tag}_manifest.csv",index=False)
    if mode!="export":
        if step<1:
            raise ValueError("Use a positive verification stride")
        validate(tag,root,dest,ctx,static,spec,u,family,step)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--check-stride",type=int,default=1)
    p.add_argument("--mode",choices=("export","check","both"),default="both")
    a=p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.check_stride,a.mode)
