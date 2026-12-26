"""Cache forest distributions without inspecting held-out targets."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.ird_data import download
from experiments.ird_split import read,selection,split,indices,REPEATS
from experiments.transfer import BANKS,leaf_forecast


def signature(x,y,tr,va,te,seed,f):
    """Include training labels, never inspection labels, in the input signature."""
    digest=hashlib.sha256(repr((BANKS,seed,f)).encode())
    for a in (x,y[tr],tr,va,te):
        digest.update(str((a.shape,a.dtype)).encode())
        digest.update(np.ascontiguousarray(a).view("u1"))
    return digest.hexdigest()


def build(x,y,tr,seed,f):
    low,high=float(np.min(y[tr])),float(np.max(y[tr]))
    if not high>low:
        raise ValueError("Constant training target")
    ids=np.rint(100*(y[tr]-low)/(high-low)).astype(int)
    def forest(j,spec):
        return leaf_forecast(x,y,tr,ids,spec,seed*1000+37*f+j)
    ref=forest(0,BANKS[0])
    pool,plain=ref.copy(),ref.copy()
    for j,spec in enumerate(BANKS[1:],start=1):
        pool+=forest(j,spec)
    for j in range(5,9):
        plain+=forest(j,BANKS[0])
    return dict(reference=ref.astype("f4"),pool=(pool/5.).astype("f4"),
                homogeneous=(plain/5.).astype("f4"),low=low,high=high)


def prepare(name,root,seeds=REPEATS):
    table=read(root,name)
    x=table.iloc[:,1:].to_numpy("f4")
    y=table.iloc[:,0].to_numpy(float)
    folder=root/"forecasts"/name
    folder.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    for seed in seeds:
        folds,_=split(x,seed)
        for f in range(5):
            tr,va,te=indices(folds,f)
            digest=signature(x,y,tr,va,te,seed,f)
            path=folder/f"r{seed}_f{f}.npz"
            if path.exists():
                with np.load(path) as z:
                    if z["digest"].item()!=digest:
                        raise ValueError("Cached forecast alignment changed")
                continue
            values=build(x,y,tr,seed,f)
            tmp=path.with_suffix(".part.npz")
            np.savez(tmp,digest=digest,**values)
            tmp.replace(path)
            print(name,seed,f,len(tr),len(va),len(te),round(time.monotonic()-start,1),flush=True)


def selected(root):
    pd.testing.assert_frame_equal(download(root),pd.read_csv("results/ird_manifest.csv"))
    table=selection(root)
    pd.testing.assert_frame_equal(table,pd.read_csv("results/ird_selection.csv"))
    return sorted(table.query("reason=='include'").itertuples(),key=lambda a:a.columns*a.rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("names",nargs="*")
    a=p.parse_args()
    with threadpool_limits(limits=1):
        for row in selected(a.root):
            if not a.names or row.dataset in a.names:
                prepare(row.dataset,a.root)
