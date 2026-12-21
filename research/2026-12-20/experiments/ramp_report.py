"""Compact public replication tables for P73 and P74. Require both runs on identical fits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(ramp,endpoint):
    key = ["dataset","bank","split"]
    unit = ["direction","seed","fold"] if "seed" in ramp else ["seconds","fold"]
    group = key+unit+["method"]
    if ("stage" in ramp and ("stage" not in endpoint or ramp.stage.nunique()!=1
            or not endpoint.stage.eq(ramp.stage.iloc[0]).all())):
        raise ValueError("Mixed evaluation stages")
    for df in (ramp,endpoint):
        if df.duplicated(group).any() or df[group].isna().any().any():
            raise ValueError("Missing or duplicate fit identifiers")
        if not (df.all_prices==(df.worst<=1.e-9)).all() or not np.isfinite(
                df[["worst","average","crossed","n","protected"]]).all().all():
            raise ValueError("Malformed risk comparison")
    a = ramp[ramp.method=="P73"].set_index(key+unit).sort_index()
    b = endpoint[endpoint.method=="P73"].set_index(key+unit).sort_index()
    losses = [f"loss{i}" for i in range(9)]
    raw = ramp[ramp.method=="raw"].set_index(key+unit).sort_index()[losses]
    if not a.index.equals(b.index) or not a.index.equals(raw.index) or not len(a):
        raise ValueError("Incompatible runs")
    for name in ("worst","average","n","crossed","protected","all_prices",*losses):
        np.testing.assert_array_equal(a[name],b[name])
    for src in (ramp,endpoint):
        for name,part in src.groupby("method"):
            if not a.index.equals(part.set_index(key+unit).sort_index().index):
                raise ValueError(f"Incomplete method {name}")
    fields = a.reset_index().groupby(key).agg(
        fits=("n","size"),rows=("n","sum"),crossed=("crossed","sum"),
        crossing_fits=("crossed",lambda v:(v>0).sum()),messages=("decisions","sum"),
        internal=("interior","sum"),moves=("moves","sum"),separate=("separate","sum"),
        common_changed=("separate_cut","sum"),bits=("bits","mean")).reset_index()
    rows = []
    for src in (ramp[~ramp.method.isin(["raw","P73","cut"])],endpoint):
        for name,part in src.groupby(key+["method"]):
            df = part.set_index(key+unit).sort_index()
            diff = a.loc[df.index,"all_prices"].astype(int)-df.all_prices.astype(int)
            delta = (df[losses]-raw.loc[df.index]).to_numpy()
            if not np.isfinite(delta).all():
                raise ValueError("Invalid per-price loss")
            np.testing.assert_allclose(delta.max(axis=1),df.worst,atol=1.e-12,rtol=1.e-10)
            np.testing.assert_allclose(delta.mean(axis=1),df.average,atol=1.e-12,rtol=1.e-10)
            np.testing.assert_array_equal((delta>1.e-4).any(axis=1),df.worst>1.e-4)
            rows.append(dict(zip(key+["method"],name),fits=len(part),
                protected=int(part.all_prices.sum()),individual=int(part.protected.sum()),
                individual_failures_1e4=int((delta>1.e-4).sum()),
                individual_failures=int(9*len(part)-part.protected.sum()),
                active=int((part.crossed>0).sum()),
                protected_active=int((part.all_prices&(part.crossed>0)).sum()),
                failures_1e4=int((part.worst>1.e-4).sum()),failures_1e3=int((part.worst>1.e-3).sum()),
                mean=float(part.average.mean()),mean_worst=float(part.worst.mean()),
                maximum=float(part.worst.max()),p73_wins=int((diff>0).sum()),
                p73_losses=int((diff<0).sum()),
                different_fits=int((part.changes>0).sum()) if "changes" in part else np.nan,
                different_rows=int(part.changes.sum()) if "changes" in part else np.nan))
    return fields,pd.DataFrame(rows)


def write(root,stage,tags):
    if stage=="numeric":
        if tags:
            raise ValueError("Use all numeric tasks")
        paths = [Path("numeric.csv")]
    elif not tags:
        raise ValueError("Specify catalogues")
    else:
        paths = [Path(stage)/(t+".csv") for t in tags]
    data = [pd.concat([pd.read_csv(root/mode/p) for p in paths],ignore_index=True)
            for mode in ("ramp","endpoint")]
    dest = root/"prices"
    dest.mkdir(parents=True,exist_ok=True)
    tables = summarize(*data)
    for key,tab in zip(("gates","prices"),tables):
        tab.to_csv(dest/f"{stage}_{key}.csv",index=False,float_format="%.16g")
    print(tables[1].query("split=='test'").groupby("method")[
        ["fits","protected","individual","failures_1e4","p73_wins","p73_losses"]].sum())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="*")
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--stage",choices=["numeric","prefix","pilot","full","archive"],required=True)
    a = p.parse_args()
    write(a.root,a.stage,a.tags)
