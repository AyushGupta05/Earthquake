"""P38. Refits with the calibration data included and simpler postprocessors."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments.frontier import wmed
from experiments.landmark import grid
from experiments.ordered_pool import choose,readout
from experiments.price_core import Market
from experiments.projection import UniformBins
from experiments.residual import select,refit,predict
from experiments.signs import features
from experiments.transfer import LOW,BANKS,leaf_forecast


def trees(x,y,fit,eval_rows,seed,k):
    low,high=float(y[fit].min()),float(y[fit].max())
    scale=(high-low)/10.
    if scale<=0. or np.intersect1d(fit,eval_rows).size:
        raise ValueError("Empty target range or overlapping sets")
    ids=np.rint(10.*(y[fit]-low)/scale).astype(int)
    pool=np.zeros((len(eval_rows),101))
    for j,spec in enumerate(BANKS):
        part=leaf_forecast(x,y,fit,ids,spec,seed*1000+37*k+j)[eval_rows]
        if j==0:
            reference=part.copy()
        pool+=part/len(BANKS)
    p=UniformBins(pool,LOW)
    estimates={"RF64":reference_median(reference,low,scale),
               "forest320":reference_median(pool,low,scale),
               "forest_mean":low+scale*np.einsum("ij,j->i",p.p,np.arange(101)*.1)}
    return estimates,pool,low,high


def reference_median(prob,low,scale):
    return low+scale*(UniformBins(prob,LOW).quantile(.5)-4.)


def dense(y):
    if not y.max()>y.min():
        raise ValueError("Cannot smooth a constant target")
    ids=np.rint(100.*(y-y.min())/(y.max()-y.min())).astype(int)
    count=np.bincount(ids,minlength=101)
    density=gaussian_filter1d(count.astype(float),2.,mode="reflect")
    return 1./np.sqrt(density[ids])


def tree(x,y,xt,w,small=False,loss="absolute_error"):
    if w.shape!=y.shape or (w<=0.).any() or len(x)!=len(y) or not np.isfinite(w).all():
        raise ValueError("Need positive aligned weights")
    model=HistGradientBoostingRegressor(loss=loss,max_iter=80 if small else 180,
            max_leaf_nodes=15 if small else 31,min_samples_leaf=30 if small else 15,
            learning_rate=.07,l2_regularization=1.,random_state=3175 if small else 5971,
            early_stopping=False).fit(x,y,sample_weight=w/w.mean())
    return model.predict(xt)


def refits(x,y,fit,te,seed,k,cuts):
    """These controls can use every nontest label."""
    common,pool,low,high=trees(x,y,fit,te,seed,k)
    xc,train,xt=x[fit],y[fit],x[te]
    w=np.ones(len(train))
    common["GB_absolute"]=tree(xc,train,xt,w)
    common["GB_squared"]=tree(xc,train,xt,w,loss="squared_error")
    common["GB_density"]=tree(xc,train,xt,dense(train))
    scale=(high-low)/10.
    result={}
    for sign,cut in cuts.items():
        out=common.copy()
        origin=low if sign==1 else -high
        t=4.+(cut-origin)/scale
        tilted=wmed(UniformBins(pool[:,::sign],LOW),t,[2.,4.,8.])
        for j,c in enumerate((2,4,8)):
            out["forest_cost"+str(c)]=sign*(origin+scale*(tilted[:,j]-4.))
        for c in (2,4,8,16):
            weights=np.where(sign*train>=cut,float(c),1.)
            out["GB_cost"+str(c)]=tree(xc,train,xt,weights)
        result[sign]=out
    return result


def product(labels,t,cal,test,column,prob,obs):
    base=test[:,column]
    if obs==1. and (labels<t).all():
        return base.copy()
    if obs<1. and (labels<t).all() and (prob.prob(t)>=1.).all():
        return base.copy()
    law=Market(prob,t,labels,np.ones(len(labels)),obs)
    cost=law.costs(cal)
    return readout(test,base,choose(cost,cost[:,column]))


def calibrate(x,y,va,te,ref,pool,homogeneous,t):
    """The label argument contains calibration rows only, in their original order."""
    if (len(va)!=len(y) or np.intersect1d(va,te).size or
            any(len(a)!=len(x) for a in (ref,pool,homogeneous))):
        raise ValueError("Disjoint calibration required")
    def data(ix):
        r=UniformBins(ref[ix],LOW)
        f=UniformBins(pool[ix],LOW)
        h=UniformBins(homogeneous[ix],LOW)
        a,b=r.quantile(.5),f.quantile(.5)
        z=np.column_stack((features(f,a,t)[0],x[ix]))
        col=np.column_stack((a,b,grid(f,t)))
        full=np.column_stack((col,grid(r,t),grid(h,t)))
        return a,b,f,z,col,full
    _,q,law,xc,c,bank=data(va)
    r,b,_,xt,s,test=data(te)
    out=dict(reference=r,pool=b)
    out["price_base"]=product(y,t,c,s,0,law,1.)
    out["price_pool"]=product(y,t,c[:,1:],s[:,1:],0,law,1.)
    out["price_three"]=product(y,t,bank,test,0,law,1.)
    out["price_three_soft"]=product(y,t,bank,test,0,law,.5)
    w=np.ones(len(y))
    out["cal_absolute"]=b+tree(xc,y-q,xt,w,True)
    out["cal_squared"]=b+tree(xc,y-q,xt,w,True,"squared_error")
    out["cal_cost4"]=b+tree(xc,y-q,xt,np.where(y>=t,4.,1.),True)
    _,group=np.unique(x[va],axis=0,return_inverse=True)
    def blocks(train,val):
        return xc[train],q[train],xc[val],q[val]
    settings=select(y,t,group,w,1.,blocks,False)
    models=refit(xc,y,q,w,t,1.,settings)
    for name,est in predict(models,settings,xt,b,t,False).items():
        out["cal_"+name]=est
    if not all(a.shape==(len(te),) and np.isfinite(a).all() for a in out.values()):
        raise ArithmeticError("Missing control estimates")
    return out
