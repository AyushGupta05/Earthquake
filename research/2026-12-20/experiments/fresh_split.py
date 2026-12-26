"""P67. Immutable training, calibration and evaluation assignments by sequence."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.event_matches import CUT,exclusion
from experiments.local_fit import PRIMARY,EXTRA,digest_array
from experiments.metrics import metadata
from experiments.replay import THRESHOLDS
from experiments.replay_identity import file_id
from experiments.training_panel import stratify


@dataclass(frozen=True)
class Budget:
    size: int
    epochs: int
    width: float
    seeds: tuple = PRIMARY
    more: tuple = EXTRA
    batch: int = 1024
    panel: int = 24000
    subset: int = 0


BUDGETS = {
    "pilot":Budget(32768,8,.5),
    "full":Budget(0,10,1.),
    "smoke":Budget(512,1,.5,PRIMARY[:1],EXTRA[:1],128,512,512)}


@dataclass
class Assignment:
    testfold: int
    calfold: int
    train: np.ndarray
    panel: np.ndarray
    weights: np.ndarray
    test: np.ndarray
    cal_size: int
    available: int

    def output(self):
        return np.r_[self.panel,self.test]

    def describe(self):
        return dict(testfold=self.testfold,calfold=int(self.calfold),calibration=self.cal_size,
                    available=self.available,train=len(self.train),panel=len(self.panel),
                    test=len(self.test),digest=[digest_array(x) for x in
                    (self.train,self.panel,self.weights,self.test)])


def subset(ids,size,seed):
    if size and len(ids)>size:
        return np.sort(np.random.default_rng(seed).choice(ids,size,replace=False))
    return ids


def assign(fold,seq,y,t,good,k,scale):
    fold,seq,y,good = map(np.asarray,(fold,seq,y,good))
    if (y.ndim!=1 or k not in range(5) or set(np.unique(fold))!=set(range(5))
            or any(x.shape!=y.shape for x in (fold,seq,good)) or good.dtype.kind!="b"
            or not np.isfinite(y).all() or not np.isfinite(t) or scale not in BUDGETS):
        raise ValueError("Need complete records on five original folds")
    _,inverse = np.unique(seq,return_inverse=True)
    check = np.full(inverse.max()+1,-1,int)
    check[inverse] = fold
    if not np.array_equal(check[inverse],fold):
        raise ValueError("An earthquake sequence spans multiple roles")
    budget = BUDGETS[scale]
    for gap in range(1,5):
        other = (k+gap)%5
        calibration = np.flatnonzero(good&(fold==other))
        if len(np.unique(seq[calibration]))>=5:
            break
    else:
        raise ValueError("Insufficient independent sequences for calibration")
    tr = np.flatnonzero(good&(fold!=k)&(fold!=other))
    if len(tr)<2:
        raise ValueError("Missing neural training sample")
    ix,w = stratify(calibration,y[calibration],t,budget.panel,96200+k)
    train = subset(tr,budget.size,96100+k)
    test = subset(np.flatnonzero(fold==k),budget.subset,96300+k)
    if (np.unique(seq[ix]).size<3 or (fold[ix]!=other).any() or not good[ix].all()
            or not np.isclose(w.sum(),len(calibration)) or not np.isfinite(w).all()
            or len(np.unique(ix))!=len(ix) or not np.all(w>0.)):
        raise ValueError("Insufficient or mislabeled calibration panel")
    return Assignment(k,other,train,ix,w,test,len(calibration),len(tr))


def clean(root,tag,fold):
    checks = exclusion(tag,root,list(CUT))
    with np.load(root/tag/"overlap.npz") as z:
        np.testing.assert_array_equal(z["fold"],fold)
        return ~(checks["broad_fold"]|checks["waveform_cross"]|z["zero"].any(1))


def source_id(base):
    files = ["meta.npz","overlap.npz","shared_origins.npz","motion.npz","spectra.npy","spectra.json"]
    return {f:file_id(base/f) for f in files}


def prepare(root,tag,scale):
    y,fold,event,seq = metadata(root/tag,tag)
    good = clean(root,tag,fold)
    roles = [assign(fold,seq,y,THRESHOLDS[tag],good,k,scale) for k in range(5)]
    if scale!="smoke":
        np.testing.assert_array_equal(np.sort(np.concatenate([r.test for r in roles])),np.arange(len(y)))
    table = []
    high = y>=THRESHOLDS[tag]
    for r in roles:
        row = dict(catalogue=tag,scale=scale,**r.describe(),test_clean=int(good[r.test].sum()))
        for key,ix in (("train",r.train),("panel",r.panel),("test",r.test)):
            row[key+"_high"] = int(high[ix].sum())
            row[key+"_events"] = len(np.unique(event[ix]))
            row[key+"_seq"] = len(np.unique(seq[ix]))
            row[key+"_high_seq"] = len(np.unique(seq[ix][high[ix]]))
        table.append(row)
    return roles,pd.DataFrame(table),good


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results/fresh"))
    p.add_argument("--tags",nargs="+",choices=tuple(THRESHOLDS),default=list(THRESHOLDS))
    p.add_argument("--scales",nargs="+",choices=tuple(BUDGETS),default=["pilot","full"])
    a = p.parse_args()
    a.dest.mkdir(parents=True,exist_ok=True)
    for s in a.scales:
        for name in a.tags:
            _,df,_ = prepare(a.root,name,s)
            df.to_csv(a.dest/f"{name}_{s}_splits.csv",index=False)
            print(name,s,df[["train","panel","test","test_clean","test_high"]].sum().to_dict())
