"""Audit the fixed export grid, including conservative upper bounds on boundary repairs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.metrics import metadata
from experiments.replay import DURATIONS
from experiments.screen import HEADS


def forecast_paths(root, tag):
    """Only neural head outputs use the local idx/pmf record schema."""
    if tag.endswith("_local"):
        for head in sorted(HEADS):
            yield from sorted((root/tag/head).glob("f?_s*.npz"))
    yield from sorted((root/(tag.split("_")[0]+"_ordered")).glob("f?_s*.npz"))


def inspect(p, batch=16384):
    """Every repaired histogram has zero mass in all interior float16 bins.

    The converse need not hold, so count all such rows including ordinary saturation.
    """
    if p.ndim!=3 or p.shape[1:]!=(3,101):
        raise ValueError("Expected a record by deadline by bin tensor")
    mass=np.empty(p.shape[:2],dtype=float)
    mask=np.zeros_like(mass,dtype=bool)
    for i in range(0,len(p),batch):
        x=p[i:i+batch].astype(np.float32)
        s=x.sum(2,dtype=float)
        if (x<0).any() or not np.isfinite(s).all() or (s<=0).any():
            raise ValueError("Empty, negative or nonfinite exported PMF")
        mass[i:i+len(x)]=s
        mask[i:i+len(x)]=x[:,:,1:-1].max(axis=2)==0.
    return mass,mask


def audit(tag,root,dest,action_scope="none"):
    source=tag.split("_")[0]
    y,fold,_,_=metadata(root/source,source,full=source!="ceed")
    high=y>=CUTOFF[tag]
    flags=np.zeros((len(y),3),bool)
    rows=[]
    def add(p,head,scope,idx):
        mass,mask=inspect(p)
        if mass.shape!=(len(idx),3):
            raise ValueError("Misaligned PMFs")
        flags[idx]|=mask
        for j,d in enumerate(DURATIONS):
            edge=mask[:,j]
            records=idx[edge]
            rows.append(dict(catalogue=tag,head=head,unit=scope,seconds=d,n=len(idx),
                             mass_min=mass[:,j].min(),mass_max=mass[:,j].max(),
                             below_99=np.sum(mass[:,j]<.99),below_half=np.sum(mass[:,j]<.5),
                             boundary_only=len(records),boundary_only_high=high[records].sum(),
                             example_rows=" ".join(map(str,records[:20]))))
    identities=sorted((root/tag).glob("*_identity.npy"))
    if len(identities)<5:
        raise ValueError("Need the complete original panel")
    for path in identities:
        add(np.load(path,mmap_mode="r"),path.stem.split("_")[0],"ensemble",np.arange(len(y)))
    paths = list(forecast_paths(root, tag))
    for p in paths:
        with np.load(p) as z:
            f=int(p.stem[1])
            idx=z["idx"]
            if len(np.unique(idx))!=len(idx) or not np.array_equal(idx[fold[idx]==f],np.flatnonzero(fold==f)):
                raise ValueError("Unrecognized fold in local forecast")
            # Count even a repair in the price-fitting panel of a different fold.
            add(z["pmf"],p.parent.name,p.stem,idx)
    df=pd.DataFrame(rows)
    df.to_csv(dest/f"grid_{tag}.csv",index=False)
    print(tag,len(identities),"ensemble PMFs",len(paths),"single-model exports",
          df.boundary_only.sum(),"boundary-only forecasts",flags.any(1).sum(),"distinct records")
    if action_scope=="none":
        return
    from experiments.scorecard import predictions
    pts=predictions(tag,root,base_only=action_scope=="base")
    rows=[]
    excluded=flags.any(1)
    for name,a in pts.items():
        for j,d in enumerate(DURATIONS):
            diff=abs(a[:,j].astype(float)-y)-abs(pts["mix"][:,j].astype(float)-y)
            rows.append(dict(catalogue=tag,method=name,seconds=d,exclude=excluded.sum(),
                             exclude_high=(excluded&high).sum(),d_MAE=diff.mean(),d_tail=diff[high].mean(),
                             kept_MAE=diff[~excluded].mean(),kept_tail=diff[high&~excluded].mean(),
                             mae_effect=diff[~excluded].mean()-diff.mean()))
    pd.DataFrame(rows).to_csv(dest/f"grid_sensitivity_{tag}_{action_scope}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--actions",choices=("base","full","none"),default="none")
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args=p.parse_args()
    for tag in args.catalogues:
        audit(tag,args.root,args.dest,args.actions)
