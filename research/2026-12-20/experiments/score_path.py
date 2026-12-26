"""Out-of-fold raw median comparisons for the path mixture experiment."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.local_fit import PRIMARY
from experiments.metrics import metadata, summarize
from experiments.path_response import VARIANTS
from experiments.replay import DURATIONS, median
from experiments.response import FAMILIES


def raw(cat, root, folder, variants, seeds):
    y,fold,ev,seq = metadata(root/cat,cat,full=cat!="ceed")
    t = CUTOFF["ceed_local" if cat=="ceed" else cat]
    local = cat in ("ceed","geofon")
    path = root/(cat+"_local")/f"actions_m{t}.npz" if local else root/cat/"actions.npz"
    with np.load(path) as data:
        predictions = {h:data[h] for h in ("mix","pool","eqgr","eqdgr","free15") if h in data}
    for name in FAMILIES:
        file = root/(cat+"_response")/(name+"_identity.npy")
        if file.is_file():
            predictions[name] = median(np.load(file,mmap_mode="r")).astype(float)
    rows = []
    for name in variants:
        q = np.lib.format.open_memmap(folder/(name+"_part.npy"),"w+","f2",(len(y),3,101))
        for f in range(5):
            ix = np.flatnonzero(fold==f)
            block = np.zeros((len(ix),3,101),dtype="f4")
            for seed in seeds:
                file = folder/name/f"f{f}_s{seed}.npz"
                with np.load(file) as z:
                    if (int(z["n_train"])!=len(y)-len(ix) or int(z["n_test"])!=len(ix)
                            or not np.array_equal(z["idx"][:len(ix)],ix)
                            or np.any(fold[z["idx"][len(ix):]]==f)):
                        raise ValueError("Invalid slice or panel")
                    block += z["pmf"][:len(ix)]
                    terms = z["losses"][-1]
                    rows.append(dict(catalogue=cat,fold=f,method=name,seed=seed,params=int(z["n_params"]),
                                     posterior_nll=terms[0],prior_nll=terms[1],joint_nll=terms[2]))
            q[ix] = (block/len(seeds)).astype("f2")
        q.flush()
        predictions[name] = median(q).astype(float)
        (folder/(name+"_part.npy")).replace(folder/(name+"_identity.npy"))
    scores = []
    for ref in ("mix","free15","static","eqdgr","auxiliary","wide","latent","bounded"):
        if ref not in predictions:
            continue
        for name,a in predictions.items():
            for j,sec in enumerate(DURATIONS):
                x,r = a[:,j],predictions[ref][:,j]
                scores.append(dict(catalogue=cat,method=name,seconds=sec,reference=ref,
                                   **summarize(y,ev,seq,t,x,r),**cvar_band(abs(x-y),abs(r-y))))
    return pd.DataFrame(rows),pd.DataFrame(scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogue",choices=[k for k in CUTOFF if not k.endswith("_local")]+["ceed"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--variants",choices=VARIANTS,nargs="+",default=VARIANTS)
    p.add_argument("--seeds",type=int,nargs="+",default=PRIMARY)
    p.add_argument("--label",default="path")
    args=p.parse_args()
    cat=args.catalogue
    runs,frame=raw(cat,args.root,args.root/(cat+"_"+args.label),args.variants,args.seeds)
    runs.to_csv(args.dest/f"{args.label}_runs_{cat}.csv",index=False)
    frame.to_csv(args.dest/f"{args.label}_{cat}.csv",index=False,float_format="%.12g")
    print(frame[frame.reference=="mix"][["method","seconds","MAE","d_MAE","tail_MAE","d_tail",
                                          "worst_d_CVaR"]].round(5).to_string(index=False))
