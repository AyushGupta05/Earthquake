"""P83. Separate large-earthquake and M4 thresholds and account for extra models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.compact import preserve
from experiments.decision import CUTOFF
from experiments.metrics import event_avg,worst
from experiments.progress_audit import endpoints
from experiments.replay import DURATIONS,THRESHOLDS
from experiments.time_audit import STAGES


GROUPS = {"P78":"progress","P79":"potential","P80":"width","P82":"deadline"}


def protect(q,r,t,all_high=False):
    x,r = np.asarray(q,float),np.asarray(r,float)
    if x.ndim!=1 or x.shape!=r.shape or not np.isfinite([x,r]).all() or not 4.05<t<np.inf:
        raise ValueError("One deadline, two matching forecasts and cutoff above M4 required")
    levels = [3.95,4.,t-.05,t]
    x = preserve(x,r,levels)
    if all_high:
        x = np.where(r>=t,r,np.maximum(x,r))
    if any(np.any((x>=cut)!=(r>=cut)) for cut in levels):
        raise ArithmeticError("Crossed protected threshold")
    return x


def changes(x,r,y,pred,label):
    before,after,truth = r>=pred,x>=pred,y>=label
    extra = ~before&after
    lost = before&~after
    return dict(predicted=pred,observed=label,baseline=int(before.sum()),issued=int(after.sum()),
                flips=int((before!=after).sum()),extra_true=int((extra&truth).sum()),
                extra_false=int((extra&~truth).sum()),lost_true=int((lost&truth).sum()),
                lost_false=int((lost&~truth).sum()),small_before=int((before&(y<3.5)).sum()),
                small_after=int((after&(y<3.5)).sum()),small_n=int((y<3.5).sum()))


def cases(q,mix,pool,t,n):
    yield "raw",n,q
    for name,refer,cost in (("pool",pool,n),("mix",mix,5 if n==3 else n)):
        for locked in (False,True):
            yield name+("_safe" if locked else "_side"),cost,protect(q,refer,t,locked)


def versions(root,results,tag,stage,refs):
    p = root/tag
    key = "P69" if stage.startswith("three-") else "P58"
    if key=="P69":
        loc = results/"three"/("archive" if stage=="three-prefix" else stage[6:])/(tag+"_ledger.csv")
    elif stage in ("archive","prefix"):
        loc = results/("ledger_"+tag+"_compact"+("_prefix" if stage=="prefix" else "")+".csv")
    else:
        loc = results/"fresh"/stage/"matched"/(tag+"_ledger.csv")
    yield key,refs[key],loc
    for label,group in GROUPS.items():
        path = p/(group+"_"+stage)/"predictions.npz"
        with np.load(path) as z:
            np.testing.assert_array_equal(z["mix"],refs["mix"])
            value = z[label]
        yield label,value,results/group/stage/(tag+"_ledger.csv")


def audit(root,results,tag,stage):
    ctx,refs,_ = endpoints(root,tag,stage)
    t,y,ev = CUTOFF[tag],ctx["y"],ctx["ev"]
    high = y>=t
    if not high.any():
        raise ValueError("No high labels")
    base = 3 if stage.startswith("three-") else 15
    rows,risk = [],[]
    for method,matrix,path in versions(root,results,tag,stage,refs):
        if matrix.shape!=(len(y),3) or not np.isfinite(matrix).all():
            raise ValueError("Missing or misaligned forecast")
        ledger = pd.read_csv(path)
        ledger = ledger[ledger.method==method].set_index("seconds",verify_integrity=True)
        for j,d in enumerate(DURATIONS):
            r,p = refs["mix"][:,j],refs["pool"][:,j]
            old,pool_loss = abs(r-y),abs(p-y)
            ref95,ref99 = worst(old),worst(old,.01)
            for rule,n,x in cases(matrix[:,j],r,p,t,base):
                k = dict(catalogue=tag,stage=stage,method=method,seconds=d,rule=rule,models=n)
                counts = {}
                for name,a,b in (("large",t,t),("M4",4.,4.),("rounded_M4",3.95,4.)):
                    line = changes(x,r,y,a,b)
                    rows.append(dict(**k,decision=name,**line))
                    counts[name] = line
                error = abs(y-x)
                delta = error-old
                shift = error-pool_loss
                overall,tail = delta.mean(),delta[high].mean()
                pool,upper = shift.mean(),shift[high].mean()
                if rule=="raw":
                    line = ledger.loc[d]
                    for a,b in (("new_false","extra_false"),("new_true","extra_true"),
                                ("lost_true","lost_true"),("lost_false","lost_false")):
                        if int(line[a])!=counts["large"][b]:
                            raise ArithmeticError("Large label count mismatch")
                    if int(line.alert_flips)!=counts["rounded_M4"]["flips"]:
                        raise ArithmeticError("Rounded M4 count mismatch")
                    np.testing.assert_allclose([overall,tail],[line.d_MAE,line.d_tail],rtol=0.,atol=1.e-10)
                if (rule=="mix_safe" and (delta[high]>0.).any() or
                        rule=="pool_safe" and (shift[high]>0.).any()):
                    raise ArithmeticError("Worse for a protected high outcome")
                risk.append(dict(**k,records=len(y),high_records=int(high.sum()),
                       d_MAE=overall,d_tail=tail,point_pass=overall<=0. and tail<0.,
                       d_pool=pool,d_pool_tail=upper,pool_pass=pool<=0. and upper<0.,
                       event_all=event_avg(delta,ev),event_tail=event_avg(delta[high],ev[high]),
                       worst5=worst(error)-ref95,worst1=worst(error,.01)-ref99,
                       harmed=int((delta[high]>0.).sum()),harmed_pool=int((shift[high]>0.).sum()),
                       changed=int((x!=r).sum()),improved=int((delta[high]<0.).sum())))
    dest = results/"boundaries"/stage
    dest.mkdir(parents=True,exist_ok=True)
    for suffix,data in (("counts",rows),("risks",risk)):
        pd.DataFrame(data).to_csv(dest/f"{tag}_{suffix}.csv",index=False,float_format="%.17g")
    print(tag,stage,"verified",len(rows),"decision rows",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--stage",choices=STAGES,required=True)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--results",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            audit(a.root,a.results,tag,a.stage)
