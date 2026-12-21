"""P80. Fit on restricted intervals, preserving the calibration and control assignments."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.progress_audit import endpoints,score
from experiments.prox_audit import calibrated
from experiments.proximal import Potential
from experiments.replay import THRESHOLDS
from experiments.replay_identity import file_id
from experiments.time_audit import STAGES
from experiments.width_rule import compare,Narrow,move


def reference(folder,tag,stage,k,d,digest,test):
    data = json.loads((folder/f"f{k}_{d}.json").read_text())
    if (data["catalogue"],data["stage"],data["fold"],data["seconds"],
            data["original"],data["protocol"])!=(tag,stage,k,d,digest,79):
        raise ValueError("Unexpected wide fit")
    return Potential.restore(data["rule"]).predict(*test)


def run(root,rules,dest,tag,stage):
    ctx,refs,ctrl = endpoints(root,tag,stage)
    out,design = {},[]
    base = root/tag/("potential_"+stage)
    folder = root/tag/("width_"+stage)
    folder.mkdir(parents=True,exist_ok=True)
    with np.load(base/"predictions.npz") as z:
        np.testing.assert_array_equal(z["mix"],refs["mix"])
        refs["P79"],refs["P78"] = z["P79"],z["P78"]
    counts = np.zeros(refs["mix"].shape,np.int8)
    for role,j,d,g,digest,cal in calibrated(root,rules,tag,stage,ctx,refs):
        ix,te,k = role.panel,role.test,role.testfold
        test = ctrl["anchor"][te,j],ctrl["tilt"][te,j]
        share = g*np.sqrt(d/5.)
        np.testing.assert_allclose(move(*test,share),refs["P78"][te,j],rtol=0.,atol=1.e-9)
        wide = reference(base,tag,stage,k,d,digest,test)
        np.testing.assert_array_equal(wide,refs["P79"][te,j])
        values,rule,stats = compare(*cal[:2],ctx["y"][ix],role.weights,ctx["seq"][ix],
                                     CUTOFF[tag],g,share,test,wide)
        for name,value in values.items():
            if name not in out:
                out[name] = np.full_like(refs["mix"],np.nan,dtype=float)
            out[name][te,j] = value
        counts[te,j] += 1
        info = dict(catalogue=tag,stage=stage,fold=k,seconds=d,protocol=80,original=digest)
        p = folder/f"f{k}_{d}.json"
        p.write_text(json.dumps(dict(**info,rule=rule.export()),allow_nan=False,separators=(",",":")))
        saved = Narrow.restore(json.loads(p.read_text())["rule"])
        np.testing.assert_array_equal(saved.predict(*test),values["P80"])
        design.append(dict(**info,**stats,sha256=file_id(p)))
        print(tag,stage,k,d,stats["radius"],flush=True)
    if not (counts==1).all():
        raise ValueError("Incomplete testing")
    refs["conservative"] = ctrl["anchor"]
    save(folder,"predictions",mix=refs["mix"],**out)
    score(tag,stage,ctx,refs,out,dest/stage,("P80",))
    pd.DataFrame(design).to_csv(dest/stage/f"{tag}_design.csv",index=False,float_format="%.16g")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--rules",type=Path,default=Path("results"))
    p.add_argument("--dest",type=Path,default=Path("results/width"))
    p.add_argument("--stage",choices=STAGES,required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(a.root,a.rules,a.dest,tag,a.stage)
