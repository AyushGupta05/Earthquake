"""Catalogue revisions, alternative Chile targets and stability for constrained decisions."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.metrics import metadata
from experiments.replay import DURATIONS,median
from experiments.revisions import sensitivity
from experiments.stress import relabel,both_preserved


def run(tag,root,dest,chile):
    folder=root/tag
    src=tag.split("_")[0]
    y,fold,ev,seq=metadata(root/src,src,full=src!="ceed")
    t=CUTOFF[tag]
    ref=median(np.load(folder/"mix_identity.npy",mmap_mode="r")).astype(float)
    pts={"mix":ref}
    for source in ("pool","static","joint"):
        with np.load(folder/f"quantile_{source}.npz") as z:
            pts["P11" if source=="pool" else "P11_"+source]=z["P11"]
            if source=="pool":
                pts["P11_probability"]=z["probability"]
                pts["P11_zero"]=z["zero"]
    with np.load(folder/"online.npz") as z:
        pts["P12"]=z["P12"]
        pts["clip"]=z["clip"]
    for name in ("P3","P5"):
        x=np.load(folder/f"{name}.npy")
        pts[name+"_margin_both"]=both_preserved(ref,x,t)
    if src=="chile":
        if not chile:
            raise ValueError("Specify source archive with --chile-source")
        relabel(chile,folder,pts,y,ev,seq).to_csv(dest/"late_external_labels_chile.csv",index=False)
    rows=[]
    levels=(0.,.005,.01,.025,.05,.1,.2)
    for name,a in pts.items():
        if name=="mix":
            continue
        for j,sec in enumerate(DURATIONS):
            r,x=ref[:,j],a[:,j]
            delta=abs(y-x)-abs(y-r)
            if ((x<r).any() or (delta[y>=t]>1.e-9).any()
                    or any(((r>=u)!=(x>=u)).any() for u in (3.95,t-.05,t))):
                raise ArithmeticError("Threshold or protection violation")
            panel=sensitivity(y,ev,x,r,t,levels)
            np.testing.assert_allclose([panel[0]["worst_all"],panel[0]["worst_high"]],
                                       [delta.mean(),delta[y>=t].mean()],atol=1.e-10)
            rows.extend(dict(catalogue=tag,seconds=sec,method=name,**row) for row in panel)
    pd.DataFrame(rows).to_csv(dest/f"late_revisions_{tag}.csv",index=False)
    print(tag,"additional sensitivity",len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--chile-source",type=Path)
    a=p.parse_args()
    for tag in a.catalogues:
        run(tag,a.root,a.dest,a.chile_source)
