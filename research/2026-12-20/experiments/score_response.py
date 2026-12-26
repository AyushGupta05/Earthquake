"""Performance and cross-odds diagnostics for the ordered amplitude models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.local_fit import PRIMARY
from experiments.metrics import metadata, summarize
from experiments.replay import median, DURATIONS
from experiments.response import FAMILIES


def run(cat, root, dest):
    folder = root/(cat+"_response")
    y, fold, ev, group = metadata(root/cat, cat, full=cat!="ceed")
    t = dict(geofon=7, ceed=5, chile=6)[cat]
    if cat=="chile":
        with np.load(root/cat/"actions.npz") as d:
            predictions = {h:d[h] for h in ["mix", "eqgr", "eqdgr"]}
    else:
        with np.load(root/(cat+"_local")/f"actions_m{t}.npz") as d:
            predictions = {h:d[h] for h in ["mix", "eqgr", "eqdgr","pool","free15"] if h in d}
    models, details = [], []
    for kind in FAMILIES:
        q = np.zeros((len(y),3,101), dtype="f4")
        for f in range(5):
            ix = np.flatnonzero(fold==f)
            for s in PRIMARY:
                with np.load(folder/kind/f"f{f}_s{s}.npz") as d:
                    if not np.array_equal(d["idx"],ix) or d["n_train"]!=len(y)-len(ix):
                        raise ValueError("Misaligned records")
                    q[ix] += d["pmf"].astype("f4")
                    param = d["params"]
                    models.append(dict(fold=f,kind=kind,seed=s,params=int(d["n_params"]),
                                       train_posterior=d["losses"][-1,0],
                                       train_prior=d["losses"][-1,1],train_amplitude=d["losses"][-1,2]))
                for j, sec in enumerate(DURATIONS):
                    beta,floor,knee,scale,mu = param[:,j].T
                    # Ratio of local log-odds derivatives at T and T-2.
                    def slope(m):
                        return beta*(floor+(1-floor)/(1+np.exp((m-knee)/.3)))
                    details.append(dict(fold=f,kind=kind,seed=s,seconds=sec, beta=np.median(beta),
                                        floor=np.median(floor), knee=np.median(knee), sigma=np.median(scale),
                                        amplitude_at_M35=np.median(mu),
                                        attenuation=np.median(slope(t)/slope(t-2))))
        q = (q/len(PRIMARY)).astype("f2")
        np.save(folder/(kind+"_identity.npy"),q)
        predictions[kind] = median(q).astype(float)
    scores = []
    for reference in ["mix","linear","static"]:
        for name, x in predictions.items():
            for j, sec in enumerate(DURATIONS):
                stats = summarize(y,ev,group,t,x[:,j],predictions[reference][:,j])
                scores.append(dict(method=name,reference=reference,seconds=sec,**stats))
    frame = pd.DataFrame(scores)
    frame.to_csv(dest/f"response_{cat}.csv",index=False,float_format="%.12g")
    pd.DataFrame(models).to_csv(dest/f"response_runs_{cat}.csv",index=False)
    pd.DataFrame(details).to_csv(dest/f"response_params_{cat}.csv",index=False)
    print(frame[frame.reference=="mix"][["method","seconds","MAE","d_MAE","tail_MAE","d_tail"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogue",choices=("geofon","ceed","chile"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args = p.parse_args()
    run(args.catalogue,args.root,args.dest)
