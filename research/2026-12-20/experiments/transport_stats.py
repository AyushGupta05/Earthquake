"""Paired, design-weighted errors on a previously unobserved CEED region and period."""
import numpy as np
import pandas as pd
from scipy.stats import t as student

from experiments.replay import DURATIONS


BASES = ("mix","eqdgr","pool")
METHODS = ("P49","P49_nosite","P2","P19_min","P36","P36_raw","P36_binary_mean",
           "P41","P41_open","P45_peer","P5_margin_both")


def effective(w):
    if not len(w):
        return 0.
    return float(w.sum()**2/np.sum(np.square(w,dtype=np.float64)))


def paired(delta,weight,group):
    """Survey ratio differences. Each column compares a pair of forecasts."""
    w = np.asarray(weight,float)
    if (w.ndim!=1 or delta.ndim!=2 or not len(delta.T) or delta.shape[0]!=len(group)
            or len(w)!=len(group) or (w<=0).any() or
            not np.isfinite(w).all() or not np.isfinite(delta).all()):
        raise ValueError("Expect aligned finite errors and positive weights")
    index = np.unique(group,return_inverse=True)[1]
    den = np.bincount(index,weights=w)
    g = len(den)
    n = delta.shape[1]
    result = dict(n=len(w),clusters=g,effective=effective(w),effective_clusters=effective(den),
                  weight=w.sum())
    for key in ("d","se","upper","lower","leave_min","leave_max"):
        result[key] = np.full(n,np.nan)
    if len(w):
        z = np.stack([np.bincount(index,weights=w*x) for x in delta.T],axis=1)
        result["d"] = z.sum(0)/den.sum()
        if g>1:
            loo = (z.sum(0)-z)/(den.sum()-den)[:,None]
            err = np.sqrt((g-1)/g*np.square(loo-loo.mean(0)).sum(0))
            half = student.ppf(.975,g-1)*err
            result.update(se=err,upper=result["d"]+half,lower=result["d"]-half,
                          leave_min=loo.min(0),leave_max=loo.max(0))
    return pd.DataFrame(result)


def scope(m):
    ok = np.ones(len(m["mag"]),bool)
    v = {"all":ok,"exclude_related":~m["shared"],
         "clean":~(m["shared"]|m["identical"].any(1)|m["zero"].any(1)|(m["lag"]<=0.))}
    v.update({str(i):m["year"]==i for i in np.unique(m["year"])})
    return v


def summarize(region,k,meta,points):
    y = meta["mag"].astype(float)
    seq,event,weight = (meta[name] for name in ("cluster","event","weight"))
    expected = (len(y),len(DURATIONS))
    methods = (*BASES,*METHODS)
    if any(points[name].shape!=expected for name in methods):
        raise ValueError("Missing or misordered observations")
    results = []
    for j,d in enumerate(DURATIONS):
        values = np.column_stack([points[key][:,j] for key in methods])
        error = np.abs(values-y[:,None])
        if not np.isfinite(error).all():
            raise ValueError("Bad transfer forecasts or outcomes")
        for population,select in scope(meta).items():
            for t in (4,5):
                high = select&(y>=t)
                metrics = {}
                for title,u in (("all",select),("high",high)):
                    if u.any():
                        metrics[title] = np.average(error[u],axis=0,weights=weight[u])
                    else:
                        metrics[title] = np.full(len(methods),np.nan)
                for i,ref in enumerate(BASES):
                    delta = error-error[:,i,None]
                    out = pd.DataFrame(dict(region=region,fold=k,seconds=d,population=population,
                        threshold=t,reference=ref,method=methods,mae=metrics["all"],
                        tail=metrics["high"],ref_mae=metrics["all"][i],ref_tail=metrics["high"][i]))
                    for title,u in (("all",select),("high",high)):
                        z = paired(delta[u],weight[u],seq[u])
                        ew = np.bincount(event[u],weights=weight[u])
                        z["events"] = np.count_nonzero(ew)
                        z["effective_events"] = effective(ew[ew>0])
                        out = pd.concat((out,z.add_prefix(title+"_")),axis=1)
                    out["point_pass"] = ((out.all_d<=0)&(out.high_d<0)).astype("boolean")
                    out["leave_pass"] = ((out.all_leave_max<=0)&(out.high_leave_max<0)).astype("boolean")
                    out.loc[out.high_n==0,"point_pass"] = pd.NA
                    out.loc[out.high_clusters<2,"leave_pass"] = pd.NA
                    results.append(out)
    return pd.concat(results,ignore_index=True)
