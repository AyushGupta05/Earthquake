"""Score the exported P11 policies on waveforms truncated before processing."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.quantile_audit import center,SOURCES
from experiments.quantile_budget import Policy
from experiments.quantile_rule import apply
from experiments.replay import DURATIONS,THRESHOLDS


def evaluate(cat,root,dest,sources):
    y,fold,ev,seq=metadata(root/cat,cat)
    folder=root/cat
    t=CUTOFF[cat]
    rows=[]
    for source in sources:
        records=json.loads((dest/f"quantile_fit_{cat}_{source}.json").read_text())
        fits={(a["fold"],a["seconds"]):Policy(np.array(a["thresholds"]),np.array(a["ties"]))
              for a in records}
        for stage in (("prefix","trigger") if cat=="chile" else ("prefix",)):
            with np.load(folder/f"check_{stage}_extended.npz") as z:
                ref=z["mix"].astype(float)
            pool=np.load(folder/f"check_pool_{stage}.npy",mmap_mode="r") if source!="static" else None
            static=None
            if source!="pool":
                static=(np.load(folder/"trigger_static.npy",mmap_mode="r")[:,None,:]
                        if stage=="trigger" else
                        np.load(root/(cat+"_ordered")/"full_static.npy",mmap_mode="r"))
            out=np.full_like(ref,np.nan)
            for j,sec in enumerate(DURATIONS[:ref.shape[1]]):
                for k in range(5):
                    test=np.flatnonzero(fold==k)
                    for s in range(0,len(test),8192):
                        i=test[s:s+8192]
                        f=center(None if pool is None else pool[i,j],
                                 None if static is None else static[i,j],source)
                        out[i,j]=apply(f,ref[i,j],t,fits[k,sec])
                a,r=out[:,j],ref[:,j]
                if any(((a>=z)!=(r>=z)).any() for z in (3.95,t-.05,t)) or (a<r).any():
                    raise ArithmeticError("Changed protected decision")
                stats=summarize(y,ev,seq,t,a,r)
                rows.append(dict(catalogue=cat,stage=stage,source=source,seconds=sec,
                    point_pass=stats["d_MAE"]<=0. and stats["d_tail"]<0.,**stats,**cvar_band(abs(y-a),abs(y-r))))
            np.save(folder/f"strict_{stage}_quantile_{source}.npy",out)
    table=pd.DataFrame(rows)
    label="" if set(sources)==set(SOURCES) else "_"+"_".join(sources)
    table.to_csv(dest/f"strict_quantile_{cat}{label}.csv",index=False)
    print(cat,table[["source","stage","seconds","d_MAE","d_tail","worst_d_CVaR"]].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=THRESHOLDS)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--source",nargs="+",choices=SOURCES,default=SOURCES)
    a=p.parse_args()
    for tag in a.catalogues:
        evaluate(tag,a.root,a.dest,a.source)
