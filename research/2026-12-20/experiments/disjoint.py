"""P48. Independent proper training, calibration and evaluation for one deadline."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

from experiments.landmark import grid
from experiments.lattice_rule import RATIOS
from experiments.projection import UniformBins
from experiments.revision_policy import fit
from experiments.robust_gain import action
from experiments.training_panel import stratify


MODES = {"P48":"two","P48_open":"open","P48_up":"up","P48_zero":"two",
         "P48_wide":"two","P48_end":"two","P48_row":"two"}
BOOST = {
    "reference":("absolute_error",1.,31),
    "small":("absolute_error",1.,15),
    "abs4":("absolute_error",4.,31),
    "abs16":("absolute_error",16.,31),
    "square":("squared_error",1.,31),
    "square4":("squared_error",4.,31),
    "square16":("squared_error",16.,31)
}
COLUMNS = ["reference"]+["ET"+f"{a:g}" for a in RATIOS]+["ET_mean"]+list(BOOST)[1:]


def partition(fold,groups,k):
    fold,groups = np.asarray(fold),np.asarray(groups)
    if (fold.ndim!=1 or groups.shape!=fold.shape or k not in range(5) or
            not np.issubdtype(fold.dtype,np.integer) or set(fold)!=set(range(5))):
        raise ValueError("Five complete folds required")
    test,cal = fold==k,fold==(k+1)%5
    a,b,c = map(np.flatnonzero,(~(test|cal),cal,test))
    if (np.intersect1d(groups[a],groups[b]).size or
        np.intersect1d(groups[c],groups[~test]).size):
        raise ValueError("Overlapping sequences")
    return a,b,c


def split(ctx,t,k):
    tr,ca,te = partition(ctx["fold"],ctx["seq"],k)
    ix,w = stratify(tr,ctx["y"][tr],t,96000,8671+k)
    va,v = stratify(ca,ctx["y"][ca],t,24000,9671+k)
    if w.sum()<=0. or v.sum()<=0. or not np.allclose([w.sum(),v.sum()],[len(tr),len(ca)]):
        raise ValueError("Invalid selection weights")
    return ix,w,va,v,te


def booster(x,y,w,xt,t,spec):
    loss,ratio,nodes = spec
    weight = w*np.where(y>=t,ratio,1.)
    net = HistGradientBoostingRegressor(loss=loss,max_iter=120,max_leaf_nodes=nodes,
            learning_rate=.07,min_samples_leaf=24,l2_regularization=1.,
            early_stopping=False,random_state=9247)
    net.fit(x,y,sample_weight=weight/weight.mean())
    return net.predict(xt)


def forest(x,y,w,xt,t,seed):
    """Uniform-bin distribution whose tree-specific masses use the same design weights."""
    model = ExtraTreesRegressor(n_estimators=48,min_samples_leaf=8,max_features=.5,
                    random_state=seed,n_jobs=1)
    model.fit(x,y,sample_weight=w/w.mean())
    labels = np.rint((y+.5)*10.).astype(int)
    if labels.min()<0 or labels.max()>100:
        raise ValueError("Labels outside the 101-bin earthquake range")
    out = np.zeros((len(xt),101),dtype=float)
    for tree in model.estimators_:
        ids = tree.apply(x)
        codes,native = np.unique(ids,return_inverse=True)
        h = np.bincount(101*native+labels,weights=w,minlength=101*len(codes)).reshape(-1,101)
        h /= h.sum(1,keepdims=True)
        for i in range(0,len(xt),16384):
            sl = slice(i,i+16384)
            leaf = np.searchsorted(codes,tree.apply(xt[sl]))
            out[sl] += h[leaf]
    if not np.allclose(out.sum(1),len(model.estimators_)):
        raise ArithmeticError("Invalid probability predictions")
    result = np.empty((len(xt),len(RATIOS)+1),dtype=float)
    for i in range(0,len(xt),8192):
        sl = slice(i,i+8192)
        f = UniformBins(out[sl])
        result[sl,:-1] = grid(f,t)
        result[sl,-1] = np.einsum("ij,j->i",f.p,np.linspace(-.5,9.5,101))
    return result


def bank(x,y,w,xt,t,seed):
    if (len(x)!=len(y) or np.shape(w)!=np.shape(y) or not len(x) or not len(xt) or
        not np.isfinite(y).all() or not np.isfinite(w).all() or np.any(w<=0.)):
        raise ValueError("Missing training inputs")
    etc = forest(x,y,w,xt,t,seed)
    m = [booster(x,y,w,xt,t,s) for s in BOOST.values()]
    out = np.column_stack((m[0],etc,*m[1:]))
    if not np.isfinite(out).all() or out.shape!=(len(xt),len(COLUMNS)):
        raise ValueError("Expected a complete forecast bank")
    return out


def single(x,y,t,w):
    high = y>=t
    err = abs(x-y[:,None])
    mean = np.average(err,axis=0,weights=w)
    best = int(np.argmin(mean))
    if not high.any():
        return best,0
    tail = np.average(err[high],axis=0,weights=w[high])
    profit = (mean[0]-mean).clip(0.)*(tail[0]-tail).clip(0.)
    return best,int(np.argmax(profit))


def calibrate(x,y,t,w,n,event,xt):
    if (x.shape[1]!=len(COLUMNS) or xt.shape[1]!=len(COLUMNS) or
        not np.isfinite(x).all() or not np.isfinite(xt).all()):
        raise ValueError("Unexpected expert bank")
    best,win = single(x,y,t,w)
    forecasts = {key:xt[:,i] for i,key in enumerate(COLUMNS) if key in BOOST or
                 key in ("ET1","ET_mean","ET4","ET16")}
    forecasts.update(best_mean=xt[:,best],best_joint=xt[:,win])
    log = []
    for method,mode in MODES.items():
        name = method.replace("P48","P41")
        weight,info = fit(x,t,y,w,n,event,name)
        info.update(method=method,best_mean=COLUMNS[best],best_joint=COLUMNS[win])
        for i,column in enumerate(COLUMNS):
            info["coef_"+column] = weight[i]
        log.append(info)
        forecasts[method] = action(xt,weight,t,mode)
        r = forecasts["reference"]
        if mode!="open" and any(np.any((forecasts[method]>=u)!=(r>=u)) for u in (3.95,t-.05,t)):
            raise ArithmeticError("Protected decision changed a boundary")
    return forecasts,log
