"""P133. Cross-fitted challengers with one common set of predictors and rows."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression

from experiments.frontier import wmed
from experiments.landmark import block_split
from experiments.ordered_pool import choose
from experiments.probe import design
from experiments.projection import UniformBins

RATIOS = (2,4,8,16)
WEIGHTS = (1,4,16)
FIXED = ("mix","pool","eqdgr","mean3","mean",*(f"priced{a}" for a in RATIOS))
TREES = tuple((f"{k}{a}",k,a) for k in ("abs","sq","zero") for a in WEIGHTS)
ZERO = tuple(f"zero{a}" for a in WEIGHTS)+("zero_mean","zero_median")
CANDIDATES = (*FIXED,"iso","pit",*(k for k,_,_ in TREES),"zero_mean","zero_median")
OPTIONS = dict(P133=("mix", CANDIDATES), P133_pool=("pool",CANDIDATES),
               P133_zero=("pool",("pool",*ZERO)))
LO, HI = -.55, 9.55


def vector(x,n):
    a = np.asarray(x,float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError("Expected finite scalar features")
    return a


@dataclass
class Block:
    dist: UniformBins
    simple: dict
    x: np.ndarray

    def part(self, ix):
        return Block(UniformBins(self.dist.p[ix]),{k:v[ix] for k,v in self.simple.items()},self.x[ix])


def block(mass,r,p,e,t,station,spec,motion):
    f = UniformBins(mass)
    if f.k != 101 or not np.isfinite(t):
        raise ValueError("Unexpected histogram support or threshold")
    r,p,e = (vector(a,f.n) for a in (r,p,e))
    mean = np.einsum("ij,j->i",f.p,np.linspace(-.5,9.5,101))
    fixed = dict(mix=r,pool=p,eqdgr=e,mean3=(r+p+e)/3.,mean=mean)
    fixed.update({f"priced{a}":q for a,q in zip(RATIOS,wmed(f,t,RATIOS).T,strict=True)})
    core = design(f,r,t,spec,station)["P15"]
    x = np.column_stack((core,r,p,e,mean,1.-f.prob(t),f.quantile(.01),f.quantile(.99),motion))
    if not np.isfinite(x).all():
        raise ValueError("Unusable challenger features")
    return Block(f,fixed,x)


def level(pit,w):
    a = np.argsort(pit,kind="stable")
    total = np.cumsum(w[a])
    return float(pit[a[np.searchsorted(total,.5*total[-1])]])


def residual(name,y,pool,t,w,factor):
    large = y>=t
    target = y-pool
    if name=="zero":
        target = np.where(large,target,0.)
    mass = w*np.where(large,factor,1.)
    return target,mass/mass.mean()


@dataclass
class Fit:
    iso: IsotonicRegression
    pit: float
    models: dict

    def predict(self,b):
        p = b.simple["pool"]
        out = {**b.simple,"pit":b.dist.quantile(self.pit),"iso":self.iso.predict(p)}
        for key, tree in self.models.items():
            out[key] = np.clip(p+tree.predict(b.x),LO,HI)
        bank = np.column_stack([out[k] for k in ZERO[:len(WEIGHTS)]])
        out["zero_mean"] = bank.mean(1)
        out["zero_median"] = np.median(bank,axis=1)
        if set(out)!=set(CANDIDATES):
            raise ValueError("Missing competitor")
        return {k:np.clip(vector(out[k],len(p)),LO,HI) for k in CANDIDATES}


def fit(b,y,t,w):
    p = b.simple["pool"]
    y,w = vector(y,len(p)),vector(w,len(p))
    if (w<=0.).any() or not np.isfinite(t):
        raise ValueError("Expected positive weights and a fixed threshold")
    iso = IsotonicRegression(out_of_bounds="clip").fit(p,y,sample_weight=w)
    pit = level(b.dist.prob(y).clip(0.,1.),w)
    models = {}
    for key,loss,factor in TREES:
        target,mass = residual(loss,y,p,t,w,factor)
        estimator = HistGradientBoostingRegressor(
            loss="absolute_error" if loss=="abs" else "squared_error",
            learning_rate=.07,max_iter=80,max_leaf_nodes=15,min_samples_leaf=30,
            l2_regularization=1.,early_stopping=False,random_state=3175)
        models[key] = estimator.fit(b.x,target,sample_weight=mass)
    return Fit(iso,pit,models)


def interpolate(prediction,rule):
    left,right,s = rule
    x = prediction[left]
    return x+s*(prediction[right]-x)


def combination(oof,y,w,t,base,names):
    high = y>=t
    if base not in names or len(set(names))!=len(names):
        raise ValueError("Expected distinct choices including the reference")
    err = np.abs(np.column_stack([oof[a] for a in names])-y[:,None])
    loss = np.average(err,axis=0,weights=w)
    if not high.any():
        first = names[np.argmin(loss)]
        return first,first,0.
    risks = np.stack((loss,np.average(err[high],axis=0,weights=w[high])))
    i,j,s = choose(risks,risks[:,names.index(base)],True)
    return names[i] if i>=0 else base,names[j] if j>=0 else base,s


def crossfit(b,y,w,t,groups):
    folds = block_split(groups)
    y,w = vector(y,b.dist.n),vector(w,b.dist.n)
    if len(folds)!=len(y):
        raise ValueError("Missing calibration groups")
    out = {k:np.full(len(y),np.nan) for k in CANDIDATES}
    for fold in range(3):
        ix,te = folds!=fold,folds==fold
        model = fit(b.part(ix),y[ix],t,w[ix])
        for name,v in model.predict(b.part(te)).items():
            out[name][te] = v
    if not np.isfinite(list(out.values())).all():
        raise ArithmeticError("Incomplete out-of-block forecasts")
    return out


def train(b,y,w,t,groups):
    y,w = vector(y,b.dist.n),vector(w,b.dist.n)
    oof = crossfit(b,y,w,t,groups)
    rules = {key:combination(oof,y,w,t,base,names) for key,(base,names) in OPTIONS.items()}
    full = fit(b,y,t,w)
    log = []
    for key,rule in rules.items():
        err = abs(interpolate(oof,rule)-y)
        high = y>=t
        log.append(dict(method=key,first=rule[0],second=rule[1],share=rule[2],pit=full.pit,
                        n=len(y),high=int(high.sum()),sequences=len(np.unique(groups)),
                        panel_MAE=np.average(err,weights=w),
                        panel_high=np.average(err[high],weights=w[high]) if high.any() else np.nan))
    return full,rules,log


def apply(fitted,rules,b):
    out = fitted.predict(b)
    out.update({key:interpolate(out,rule) for key,rule in rules.items()})
    return out
