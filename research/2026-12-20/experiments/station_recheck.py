"""Verify portable station bundles on entire original and deadline-specific panels."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.centered_audit import sample_data
from experiments.decision import CUTOFF
from experiments.ledger import context
from experiments.replay import DURATIONS
from experiments.station_pack import TESTS
from experiments.station_policy import FieldRules,filename,site_name


NEW = ["P45","P45_peer","P45_both","P45_cont","P45_half_site","P45_half","P45_site",
       "P45_three","P45_three_quarter","P45_three_small","P45_three_half_site",
       "P45_three_label","P45_three_both","P45_three_site","P45_three_cont"]


def targets(folder,stage,ref):
    suffix = "" if stage=="archive" else "_"+stage
    expected = {"mix":ref}
    for source,keys in {**TESTS,"steps":NEW}.items():
        stem = "strict"+suffix+"_probe" if source=="probe" and suffix else source+suffix
        with np.load(folder/(stem+".npz")) as a:
            for name in keys:
                value = a[name]
                if value.shape!=ref.shape or not np.isfinite(value).all():
                    raise ValueError("Invalid decision rows in "+stem)
                expected[name] = value
            if "mix" in a:
                np.testing.assert_array_equal(a["mix"],ref)
    return expected


def check_bundle(dest,tag,k):
    manifest = pd.read_csv(dest/f"decisions_{tag}_manifest.csv")
    ix = manifest.set_index("fold",verify_integrity=True)
    target = filename(dest,tag,k)
    if (set(ix.index)!=set(range(5)) or ix.loc[k,"file"]!=target.name or
        ix.loc[k,"size"]!=target.stat().st_size or
        ix.loc[k,"sha256"]!=sha256(target.read_bytes()).hexdigest()):
        raise ValueError("Inconsistent bundle manifest")
    return target


def run(tag,root,dest,stages):
    if not stages or len(set(stages))!=len(stages):
        raise ValueError("Provide unique stages")
    ctx = context(tag,root)
    static,signals,points = sample_data(tag,ctx,root,stages)
    with np.load(root/tag.split("_")[0]/"meta.npz") as data:
        family = data["family"]
        np.testing.assert_array_equal(ctx["station"],data["station"])
    for stage in stages:
        logs = []
        ref = points[stage]["mix"]
        pool,free,spec,motion = signals[stage]
        outputs = targets(root/tag,stage,ref)
        for k in range(5):
            model = FieldRules(check_bundle(dest,tag,k),tag,k,True)
            ids = np.flatnonzero(ctx["fold"]==k)
            if not len(ids):
                raise ValueError("Empty held-out split")
            for j,d in enumerate(DURATIONS[:ref.shape[1]]):
                error = {name:0. for name in outputs}
                for start in range(0,len(ids),4096):
                    ix = ids[start:start+4096]
                    codes = [site_name(a,b) for a,b in zip(ctx["station"][ix],family[ix])]
                    out = model.epochs[d].evaluate(free[ix,j],pool(ix,j),static[ix],spec[ix,j],
                                                   motion[ix,j],codes)
                    for name,values in outputs.items():
                        delta = values[ix,j]-out[name]
                        if delta.shape!=ix.shape or not np.isfinite(delta).all():
                            raise ArithmeticError("Invalid difference")
                        error[name] = max(error[name],float(abs(delta).max()))
                if max(error.values())>2.e-8:
                    raise ArithmeticError((tag,k,d,stage,{a:b for a,b in error.items() if b>2.e-8}))
                logs.append(dict(catalogue=tag,stage=stage,fold=k,seconds=d,rows=len(ids),**error))
            print(tag,stage,"verified",k,len(ids),flush=True)
        df = pd.DataFrame(logs)
        if df.rows.sum()!=ref.size:
            raise ArithmeticError("Incomplete validation")
        df.to_csv(dest/f"decisions_{tag}_{stage}_all.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--stages",nargs="+",choices=("archive","prefix","trigger"),default=["archive"])
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
