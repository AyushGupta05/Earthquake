"""P50. Joint comparison with three references and calibration omissions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.head_panel import read_heads
from experiments.joint_stress import measure
from experiments.ledger import context
from experiments.projection import UniformBins
from experiments.replay import DURATIONS,median
from experiments.resolution import interval
from experiments.revision_core import Revision
from experiments.screen import HEADS
from experiments.stops_audit import pool_estimate
from experiments.vote_curve import bounds,curve,quantify,worst


def train(tag,folder,ctx,dest):
    data = pd.read_csv(dest/f"vote_{tag}_fits.csv",float_precision="round_trip")
    info = data.set_index(["fold","seconds"],verify_integrity=True)
    rows = []
    t = CUTOFF[tag]
    for k in range(5):
        heads,ix,w = read_heads(folder,k,tag.endswith("_local"))
        if np.intersect1d(ctx["seq"][ix],ctx["seq"][ctx["fold"]==k]).size:
            raise ValueError("Cross-fold sequence")
        eq = median(heads["eqdgr"])
        p = np.empty_like(eq,dtype=float)
        for j in range(p.shape[1]):
            mass = np.mean([heads[key][:,j] for key in HEADS],axis=0,dtype=float)
            p[:,j] = UniformBins(mass).quantile(.5)
        q = bounds(ctx["seq"][ix],ctx["y"][ix],w,p,eq,t)
        for d in DURATIONS:
            np.testing.assert_allclose(q["coefficient"],info.loc[k,d]["common"],
                                       rtol=0.,atol=2.e-12)
        rows.append(dict(catalogue=tag,fold=k,**q))
    table = pd.DataFrame(rows)
    table.to_csv(dest/f"vote_{tag}_deletion.csv",index=False)
    return table


def forecasts(tag,stage,folder):
    suffix = "" if stage=="archive" else "_"+stage
    t = CUTOFF[tag]
    key = f"actions_m{t}" if tag.endswith("_local") else "actions"
    key = key if not suffix else f"check_{stage}_extended"
    with np.load(folder/(key+".npz")) as z:
        refs = {name:z[name].astype(float) for name in ("mix","eqdgr")}
    refs["pool"] = pool_estimate(tag,folder,stage,t)
    points = {}
    for src,cols in (("steps",["P45_peer"]),("uncross",["P36_binary_mean"]),("vote",["P49"]),
                     ("enrich",["P47_fixed50","P47_fixed75"])):
        with np.load(folder/(src+suffix+".npz")) as z:
            np.testing.assert_array_equal(z["mix"],refs["mix"])
            points.update({k:z[k].astype(float) for k in cols})
    if any(v.shape!=refs["mix"].shape or not np.isfinite(v).all()
           for v in [*refs.values(),*points.values()]):
        raise ValueError("Missing stress panels")
    return refs,points


def score(tag,stage,ctx,refs,points,fit):
    out = []
    f = ctx["fold"]
    h = fit["base"].to_numpy()
    lo,hi = [fit[key].to_numpy() for key in ("min_delete","max_delete")]
    for j,d in enumerate(DURATIONS[:refs["mix"].shape[1]]):
        for endpoint in ("all","high"):
            strict = endpoint=="high"
            ix = ctx["high"] if strict else np.ones(len(f),bool)
            y,k = ctx["y"][ix],f[ix]
            a,u,v = (points[key][ix,j] for key in ("P49","P45_peer","P36_binary_mean"))
            curves = [curve(y[k==i],u[k==i],v[k==i],len(y)) for i in range(5)]
            ref = {key:abs(y-z[ix,j]).mean() for key,z in refs.items()}
            for group in ("mix","eqdgr","pool","best"):
                key = min(ref,key=ref.get) if group=="best" else group
                r = refs[key][ix,j]
                offset = abs(y-u).mean()-ref[key]
                measured = quantify(curves,h,offset,strict)
                np.testing.assert_allclose(measured["nominal"],(abs(a-y)-abs(y-r)).mean(),
                                           atol=1.e-10,rtol=0.)
                adverse = offset+worst(curves,lo,hi)
                constant = interval(y,u,v,r,r,False)
                out.append(dict(catalogue=tag,stage=stage,seconds=d,endpoint=endpoint,
                         baseline=group,limiting=key,**measured,delete_delta=adverse,
                         delete_pass=bool(adverse<0. if strict else adverse<=0.),
                         constant_left=constant.left,constant_right=constant.right,
                         constant_min=constant.minimum))
    return pd.DataFrame(out)


def run(tag,stages,root,dest,stress):
    folder = root/tag
    ctx = context(tag,root)
    fit = train(tag,folder,ctx,dest)
    if stress:
        law = Revision(ctx["y"],ctx["ev"],np.ones(len(ctx["y"])),ctx["n"],CUTOFF[tag],0.)
    for stage in stages:
        refs,pts = forecasts(tag,stage,folder)
        table = score(tag,stage,ctx,refs,pts,fit)
        name = f"vote_{tag}_{stage}"
        table.to_csv(dest/(name+"_stability.csv"),index=False)
        top = table.query("baseline=='best'")
        print(tag,stage,"endpoint passes",top.passed.sum(),"after deletion",top.delete_pass.sum(),
              "min radii",top[["share_radius","g_radius","cost_factor"]].min().to_dict(),flush=True)
        if not stress:
            continue
        output = []
        for key,a in pts.items():
            for baseline,r in refs.items():
                for j,d in enumerate(DURATIONS[:r.shape[1]]):
                    z,_ = measure(law,a[:,j],r[:,j],None,ctx["y"],False)
                    output.extend(dict(catalogue=tag,stage=stage,method=key,baseline=baseline,
                                       seconds=d,**item) for item in z)
            print(tag,stage,key,"all three comparators",flush=True)
        pd.DataFrame(output).to_csv(dest/(name+"_joint.csv"),index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",nargs="+",choices=("archive","prefix","trigger"),default=["archive"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--stability-only",action="store_true")
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.stages,a.root,a.dest,not a.stability_only)
