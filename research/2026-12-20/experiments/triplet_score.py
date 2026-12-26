"""P69. Report the prespecified three-member comparison and permutation diagnostics."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.fresh_fit import read,token
from experiments.fresh_split import clean,prepare
from experiments.ledger import context,record
from experiments.paired_profiles import comparisons
from experiments.replay import DURATIONS,THRESHOLDS
from experiments.replay_identity import file_id
from experiments.triplet import ORDERS
from experiments.triplet_run import verify,archive_roles


MAIN = ("P69","P69_graph","pool","free_corrected")
COMPETITORS = ("mix","mixdgr","eqdgr","pool","free_corrected")


def load_results(root,folder,tag,scale):
    ctx = context(tag,root)
    config = read(folder/"run.json")
    if (config["protocol"]!=69 or config["tag"]!=tag or config["scale"]!=scale
            or any(file_id(root/name)!=digest for name,digest in config["pins"].items()
                   if name!="saved_mix")):
        raise ValueError("Different experiment inputs")
    if scale=="archive":
        roles = archive_roles(root/tag,ctx,THRESHOLDS[tag])
        if file_id(root/tag/"check_prefix_extended.npz")!=config["pins"]["saved_mix"]:
            raise ValueError("Wrong historical check")
    else:
        roles,_,_ = prepare(root,tag,scale)
        ctx["keep"] = clean(root,tag,ctx["fold"])
    if config["roles"]!=[r.describe() for r in roles]:
        raise ValueError("Training data assignments disagree")
    y = ctx["y"]
    checks,profiles,out = [],[],{}
    for r in roles:
        k = r.testfold
        base = folder/f"fold{k}"
        info = verify(base,token(config),k)
        checks.extend(info["checks"])
        profiles.extend(info["profiles"])
        with np.load(base/"test.npz") as z:
            if out and set(z.files)!=set(out):
                raise ValueError("Inconsistent columns across folds")
            for key in z.files:
                if key not in out:
                    out[key] = np.full((len(y),3),np.nan)
                v = z[key]
                if v.shape!=(len(r.test),3):
                    raise ValueError("Unexpected test shape")
                out[key][r.test] = v
    if not out or any(not np.isfinite(value).all() for value in out.values()):
        raise ValueError("Missing test examples")
    return ctx,out,pd.DataFrame(checks),pd.DataFrame(profiles)


def members(name):
    return [name,*[name+"_"+s for s in ORDERS[1:]]]


def spread(tag,scale,table):
    """The averaging in this table is over the six losses at each fixed deadline."""
    scores = []
    for method in ("P69","pool","P69_graph"):
        for d in DURATIONS:
            rows = table[(table.seconds==d)&table.method.isin(members(method))]
            if len(rows)!=len(ORDERS) or rows.method.nunique()!=len(ORDERS):
                raise ValueError("Incomplete set of seed permutations")
            dm,dh = rows.d_MAE,rows.d_tail
            scores.append(dict(catalogue=tag,scale=scale,method=method,seconds=d,
                    passes=int(((dm<=0.)&(dh<0.)).sum()),assignments=len(rows),
                    mean_d_MAE=dm.mean(),mean_d_tail=dh.mean(),
                    best_d_MAE=dm.min(),worst_d_MAE=dm.max(),
                    best_d_tail=dh.min(),worst_d_tail=dh.max()))
    return pd.DataFrame(scores)


def evaluate(tag,scale,ctx,out,dest):
    truth,high = ctx["y"],ctx["high"]
    rows = []
    for name,x in out.items():
        for j,d in enumerate(DURATIONS):
            row = record(tag,name,d,x[:,j],out["mix"][:,j],ctx)
            row.update(scale=scale,historical=scale=="archive",models=3)
            for ref in COMPETITORS:
                gap = abs(x[:,j]-truth)-abs(out[ref][:,j]-truth)
                row[f"d_{ref}_MAE"] = gap.mean()
                row[f"d_{ref}_tail"] = gap[high].mean()
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(dest/f"{tag}_ledger.csv",index=False,float_format="%.16g")
    spread(tag,scale,table).to_csv(dest/f"{tag}_seeds.csv",index=False)
    refs = list(dict.fromkeys([*COMPETITORS,*MAIN]))
    tests = comparisons(tag,ctx,{n:out[n] for n in refs},MAIN,refs)
    pd.DataFrame(tests).to_csv(dest/f"{tag}_paired.csv",index=False)
    print(table[table.method.isin(MAIN)][["method","seconds","d_MAE","d_tail","point_pass",
                       "d_pool_MAE","d_pool_tail"]].round(7).to_string(index=False))


def run(a):
    folder = a.out/a.scale/a.tag
    dest = a.dest/a.scale
    ctx,out,checks,profiles = load_results(a.root,folder,a.tag,a.scale)
    dest.mkdir(exist_ok=True,parents=True)
    checks.to_csv(dest/f"{a.tag}_checks.csv",index=False)
    profiles.to_csv(dest/f"{a.tag}_rules.csv",index=False)
    save(folder,"forecasts",**out)
    evaluate(a.tag,a.scale,ctx,out,dest)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag",choices=tuple(THRESHOLDS))
    p.add_argument("--scale",choices=("archive","pilot","full"),required=True)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--out",type=Path,default=Path(".cache/three"))
    p.add_argument("--dest",type=Path,default=Path("results/three"))
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args)
