"""Selection and tied-input split for the public numeric regression stress test."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ird_data import download


NAMES={"deltaAirlerons":"delta_ailerons_final_neat",
       "elevators":"elevators_goal_first_corrected","puma32NH":"puma32H"}
REPEATS=(3911,4951)
FAMILIES={"deltaAirlerons":"flight","ailerons":"flight","deltaElevators":"flight","elevators":"flight",
          "sulfer_2":"sulfer","sulfer_1":"sulfer","mortgage":"rates","treasury":"rates",
          "californiaHousing":"housing","house16H":"housing","housingBoston":"housing"}


def read(root, name):
    file=root/(NAMES.get(name,name)+".csv")
    return pd.read_csv(file,skipinitialspace=True)


def selection(root=Path(".cache/ird"),catalogue=Path("results/ird_catalogue.csv")):
    spec=pd.read_csv(catalogue)
    out=[]
    if not np.all(spec.position==0) or len(spec)!=62 or not spec.dataset.is_unique:
        raise ValueError("Unexpected source catalogue")
    for row in spec.itertuples():
        key=row.dataset
        reason="include"
        if key in ("appliances_energy","abalone"):
            reason="previous UCI study"
        elif key=="cpuSm":
            reason="smaller CPU view"
        elif row.nominal or row.missing!="No":
            reason="nominal or missing values per catalogue"
        elif not (500<=row.instances<=25000):
            reason="outside record count range"
        detail={}
        if reason=="include":
            frame=read(root,key)
            detail=dict(rows=len(frame),columns=frame.shape[1],header=frame.columns[0].strip())
            if frame.columns[0].strip().casefold()!=str(row.target).strip().casefold():
                reason="target name differs"
            elif frame.shape!=(row.instances,row.features+1):
                reason="source dimensions differ"
            elif not all(pd.api.types.is_numeric_dtype(d) for d in frame.dtypes):
                reason="non-numeric source values"
            else:
                z=frame.to_numpy(float)
                if not np.isfinite(z).all() or np.ptp(z[:,0])==0:
                    reason="missing or constant"
                else:
                    x=z[:,1:].astype('f4')
                    groups=np.unique(x,axis=0)
                    detail.update(unique_inputs=len(groups),levels=len(np.unique(z[:,0])))
                    if len(groups)<100:
                        reason="fewer than 100 distinct inputs"
                    if (x==z[:,0:1].astype('f4')).all(0).any():
                        reason="target copied into feature"
        out.append(dict(dataset=key,family=FAMILIES.get(key,key),reason=reason,**detail))
    return pd.DataFrame(out)


def split(x,seed=REPEATS[0],k=5):
    x=np.asarray(x,dtype="f4")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    units,group=np.unique(x,axis=0,return_inverse=True)
    group=group.reshape(-1)
    if len(units)<k:
        raise ValueError("Too few distinct rows")
    labels=np.random.default_rng(seed).permutation(len(units))%k
    return labels[group],group


def indices(fold,f,k=5):
    cal=(f+1)%k
    tr=np.flatnonzero((fold!=f)&(fold!=cal))
    va=np.flatnonzero(fold==cal)
    te=np.flatnonzero(fold==f)
    if set(np.unique(fold))!=set(range(k)) or not (0<=f<k):
        raise ValueError("Unexpected fold")
    return tr,va,te


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(".cache/ird"))
    args=parser.parse_args()
    files=download(args.root)
    pd.testing.assert_frame_equal(files,pd.read_csv("results/ird_manifest.csv"))
    table=selection(args.root)
    table.to_csv("results/ird_selection.csv",index=False)
    print(table.groupby("reason").size())
    print(table.loc[table.rows.notna(),["dataset","reason","rows","columns","unique_inputs","levels"]].to_string(index=False))
