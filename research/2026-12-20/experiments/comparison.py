"""Match performance against a common bank of historical decisions and static-response controls.

A retrospective frontier with full access to outcomes is a demanding reference,
not a deployable postprocessor. Its 'relaxed' value permits coin flips between
rules. These tables do not change the pass/fail test.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.frontier import best
from experiments.replay import DURATIONS
from experiments.scorecard import P


def assess(tag,dest):
    t = CUTOFF[tag]
    suffix = f"{tag}_m{t}" if tag.endswith("_local") else tag
    columns = ["seconds","family","ratio","d_MAE","d_tail"]
    def read(name):
        v = pd.read_csv(dest/(name+".csv"),usecols=columns)
        if not np.isfinite(v[["d_MAE","d_tail"]]).all().all() or set(v.seconds)!=set(DURATIONS):
            raise ValueError("Incomplete comparison")
        return v
    old = read("frontier_"+suffix)
    mid = read("midpoint_curves_"+tag)
    caps = read("moment_curves_"+tag)
    report = pd.read_csv(dest/f"scorecard_{tag}.csv")
    out = []
    for sec in DURATIONS:
        records = report[report.seconds==sec].set_index("method",verify_integrity=True)
        if not set(P)<=set(records.index):
            raise ValueError("One or more primary families missing")
        prior = old[old.seconds==sec]
        blend = mid[mid.seconds==sec]
        cap = caps[caps.seconds==sec]
        same = cap[cap.family.str.startswith("same_cap_")]
        static = blend[blend.family.str.startswith("static_")]
        earlier = pd.concat([prior,blend[~blend.family.str.startswith("static_")]],ignore_index=True)
        equal = pd.concat([prior[prior.family.str.startswith(("mix_","mixgr_","mixdgr_","eqgr_","eqdgr_",
                                                             "constant","protected_constant"))],
                           blend[~blend.family.str.startswith(("static_","free15_"))]],ignore_index=True)
        comparators = dict(previous=earlier,static_same_cap=same,static_any=pd.concat([cap,static]),
                           pure_bias=prior[prior.family.isin(["constant","protected_constant"])],
                           prior_six_or_fewer=equal,all_curves=pd.concat([earlier,static,cap]))
        simple = records.loc[records.index.isin(["F","ordinary","weighted_protected","eqgr",
                       "mixdgr","eqdgr","mix","mixgr","pool","free15","P10_uniform","P10_calibrated",
                       "likelihood_pool","no_static","no_distance","midpoint_w2","midpoint_w1"])]
        comparators["fixed_controls"] = simple.assign(family=simple.index,ratio=1.).reset_index(drop=True)
        for method in (*P,"F","P5_margin_both","P8_margin_both","P10_margin","P9_protected","P10_pool",
                       "P11_static","P11_joint","P11_probability"):
            row = records.loc[method]
            for kind,table in comparators.items():
                # Prevent comparisons with the target itself.
                if kind=="fixed_controls":
                    table = table[table.family!=method]
                # 1e-11 only accommodates tabulation roundoff in the curve files.
                # It never enters the primary joint success criterion.
                other = best(table,row.d_MAE+1.e-11)
                feasible = np.isfinite(other["relaxed"])
                gap = row.d_tail-other["relaxed"]
                out.append(dict(catalogue=tag,seconds=sec,target=method,rival=kind,
                             budget=row.d_MAE,d_tail=row.d_tail,points=len(table),
                             feasible=feasible,minimum_cost=table.d_MAE.min(),**other,
                             minus_relaxed=gap,strict_frontier_improvement=not feasible or gap< -1.e-11,
                             cheaper_than_all=not feasible))
    df = pd.DataFrame(out)
    df.to_csv(dest/f"matched_frontier_{tag}.csv",index=False,float_format="%.12g")
    print(tag,df[df.target.isin(P)].groupby(["target","rival"]).strict_frontier_improvement
          .sum().unstack().to_string())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--dest",type=Path,default=Path("results"))
    args = p.parse_args()
    for name in args.catalogues:
        assess(name,args.dest)
