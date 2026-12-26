"""P40. Separate alternative scales and selection, then stress all severities jointly."""
from dataclasses import dataclass
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.metrics import metadata
from experiments.paired_profiles import SOURCES,read
from experiments.replay import DURATIONS
from experiments.stress import alternative_chile_labels


def decompose(y,alt,event,ref,value,threshold):
    """Use a single matched subset, two ways of measuring magnitude and two tail memberships."""
    if (len(y)==0 or any(v.shape!=y.shape for v in (alt,event,ref,value))
            or any(not np.isfinite(v).all() for v in (y,ref,value))):
        raise ValueError("Missing original losses")
    ok=np.isfinite(alt)
    original=y>=threshold
    s=ok&original
    t=ok&(alt>=threshold)
    if not s.any() or not t.any():
        raise ValueError("No matched high labels")
    a=abs(value-y)-abs(ref-y)
    b=abs(value-alt)-abs(ref-alt)
    d00,d01,d10,d11=a[s].mean(),a[t].mean(),b[s].mean(),b[t].mean()
    scale=.5*((d10-d00)+(d11-d01))
    membership=.5*((d01-d00)+(d11-d10))
    if abs(d00+scale+membership-d11)>1.e-10:
        raise ArithmeticError("Tail attribution error")
    def count(x):
        return len(np.unique(event[x]))
    return dict(records=int(ok.sum()),events=count(ok),matched_high=int(s.sum()),
           new_high=int(t.sum()),overlap_high=int((s&t).sum()),old_events=count(s),
           new_events=count(t),overlap_events=count(s&t),
           original=a.mean(),matched=a[ok].mean(),new=b[ok].mean(),
           select_all=a[ok].mean()-a.mean(),label_all=(b[ok]-a[ok]).mean(),
           high=a[original].mean(),matched_orig=d00,matched_new=d11,
           old_cost_new_groups=d01,new_cost_old_groups=d10,
           select_high=d00-a[original].mean(),label_high=scale,membership_high=membership)


def adversary(size,num,den):
    """Largest ratio for every row of (num,den), with a separate size profile per row."""
    size,num,den=map(lambda v:np.asarray(v,float),(size,num,den))
    if (size.ndim!=1 or not len(size) or size[0]<=0. or (np.diff(size)<=0.).any() or
        num.ndim!=2 or num.shape[1]!=len(size) or len(num)==0 or num.shape!=den.shape or
        (den<0.).any() or (den.sum(1)<=0.).any() or (num[den==0.]!=0.).any() or
        any(not np.isfinite(v).all() for v in (size,num,den))):
        raise ValueError("Invalid grid of coverage profiles")
    ratio=num.sum(1)/den.sum(1)
    for iteration in range(100):
        a,b=num[:,-1],den[:,-1]
        for j in range(len(size)-2,-1,-1):
            r=np.where(a-ratio*b>0.,1.,size[j]/size[j+1])
            a=num[:,j]+r*a
            b=den[:,j]+r*b
        update=a/b
        if np.max(abs(ratio-update))<=1.e-12:
            return update,iteration+1
        ratio=update
    raise ArithmeticError("No common stopping bound for severity scan")


@dataclass
class Grid:
    cuts: np.ndarray
    size: np.ndarray
    ix: np.ndarray
    count: np.ndarray
    events: np.ndarray
    n: int

    @classmethod
    def make(cls,y,event,t):
        if (y.ndim!=1 or event.shape!=y.shape or not np.isfinite(y).all()
                or not np.isfinite(t) or not (y>=t).any()):
            raise ValueError("Empty or invalid severity support")
        _,first,inv,n=np.unique(event,return_index=True,return_inverse=True,return_counts=True)
        if not np.array_equal(y[first][inv],y):
            raise ValueError("Severity must be constant within an earthquake")
        cuts,k=np.unique(np.minimum(y,t),return_inverse=True)
        size,j=np.unique(n[inv],return_inverse=True)
        ix=len(size)*k+j
        hist=np.bincount(ix,minlength=len(cuts)*len(size)).reshape(len(cuts),-1)
        count=np.cumsum(hist[::-1],axis=0)[::-1]
        events=np.cumsum(np.bincount(k[first],minlength=len(cuts))[::-1])[::-1]
        np.testing.assert_allclose((count/size).sum(1),events)
        return cls(cuts,size,ix,count,events,len(y))

    def run(self,delta):
        if delta.shape!=(self.n,) or not np.isfinite(delta).all():
            raise ValueError("Unaligned severity losses")
        hist=np.bincount(self.ix,weights=delta,minlength=self.count.size).reshape(self.count.shape)
        num=np.cumsum(hist[::-1],axis=0)[::-1]
        den=self.count
        worst,it=adversary(self.size,num,den)
        rows=num.sum(1)/den.sum(1)
        events=(num/self.size).sum(1)/self.events
        if (worst<np.maximum(rows,events)-1.e-9).any():
            raise ArithmeticError("Adversary missed a feasible profile")
        table=pd.DataFrame(dict(cut=self.cuts,records=den.sum(1),events=self.events,
                                  row=rows,event=events,worst=worst))
        result=dict(steps=len(rows),iterations=it)
        for name,values in (("row",rows),("event",events),("worst",worst)):
            best=int(np.argmax(values))
            result.update({name+"_peak":values[best],name+"_at":self.cuts[best],
                name+"_nonpositive":int((values<=0.).sum()),name+"_all":values[0],
                name+"_high":values[-1],name+"_records":den[best].sum(),name+"_events":self.events[best]})
        return table,result


def run(tag,group,root,dest,source):
    src=tag.split("_")[0]
    folder=root/tag
    t=CUTOFF[tag]
    y,_,ev,_=metadata(root/src,src,src!="ceed")
    pts,models,refs=read(folder,tag,group)
    labels={}
    if src=="chile":
        if not source:
            raise ValueError("Need the source archive for Chile")
        z=alternative_chile_labels(source,folder)
        np.testing.assert_allclose(z["MA"].to_numpy()[ev],y,atol=1.e-4)
        labels={k:z[k].to_numpy()[ev] for k in ("MW_SIPPL","M_EXT")}
    g=Grid.make(y,ev,t)
    summary,curves,revision=[],[],[]
    for name in dict.fromkeys([*models,*refs]):
        if name=="mix":
            continue
        for j,d in enumerate(DURATIONS):
            key=dict(catalogue=tag,method=name,seconds=d)
            ref,a=(pts[k][:,j].astype(float) for k in ("mix",name))
            delta=abs(y-a)-abs(y-ref)
            curve,stats=g.run(delta)
            summary.append(dict(**key,**stats))
            curves.append(curve.assign(**key))
            for label,alt in labels.items():
                revision.append(dict(**key,label=label,**decompose(y,alt,ev,ref,a,t)))
    stem=dest/f"severity_{tag}_{group}"
    pd.DataFrame(summary).to_csv(stem.with_suffix(".csv"),index=False)
    pd.concat(curves,ignore_index=True).to_csv(dest/(stem.name+"_curves.csv.gz"),index=False,
                                               compression={"method":"gzip","mtime":0})
    if labels:
        table=pd.DataFrame(revision)
        prior=pd.read_csv(dest/f"paired_chile_labels_{group}.csv")
        match=prior[(prior.threshold==t)&(prior.method!="mix")]
        if len(match)!=len(table):
            raise ValueError("Unexpected number of alternate label scores")
        tmp=table.merge(match,on=["method","seconds","label"],validate="one_to_one")
        if len(tmp)!=len(table):
            raise ValueError("Mismatched methods")
        for k,p in (("new","d_MAE"),("matched_new","d_tail")):
            np.testing.assert_allclose(tmp[k],tmp[p],atol=1.e-10,rtol=1.e-8)
        table.to_csv(dest/(stem.name+"_sources.csv"),index=False)
    print(tag,group,"severity and scale",len(summary),len(revision),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--chile-source",type=Path)
    p.add_argument("--groups",nargs="+",choices=tuple(SOURCES),default=["core"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    arg=p.parse_args()
    for tag in arg.tags:
        for group in arg.groups:
            run(tag,group,arg.root,arg.dest,arg.chile_source)
