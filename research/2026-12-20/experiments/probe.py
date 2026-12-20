"""Learn a bounded CDF update from the paired cost of a proposed upward probe."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.signs import features
from experiments.spectral import RAW,NAMES


VIEWS=("P15","posterior","raw","contrast","sign")


def warp(f,theta):
    v=f.vector(theta)
    if (abs(v)>1.).any():
        raise ValueError("Quadratic coefficient outside [-1,1]")
    # Differentiate the corrected CDF at grid edges by exact differencing.
    g=f.cdf.clip(0.,1.)
    multiplier=1.+v[:,None]*(g[:,:-1]+g[:,1:]-1.)
    if multiplier.min()< -1.e-12:
        raise ValueError("Negative mass in CDF update")
    return UniformBins(f.p*np.maximum(multiplier,0.),f.lower,f.width)


def probe_size(f,r,t,alert=True):
    r=f.vector(r)
    width=.25*(f.quantile(.9)-f.quantile(.1))
    return np.minimum(ceiling(r,t,alert)-r,width).clip(min=0.)


def expected(f,r,d,sign=False):
    if sign:
        return (1.-f.prob(r)).clip(0.,1.)
    z=1.-(f.integral(r+d)-f.integral(r))/np.maximum(1.e-9,d)
    return np.where(d>1.e-9,z,1.-f.prob(r)).clip(0.,1.)


def observed(y,r,d,sign=False):
    pos=y>r
    if sign:
        return pos.astype(float)
    return np.where(d>1.e-9,np.clip((y-r)/np.maximum(d,1.e-9),0.,1.),pos.astype(float))


def design(f,r,t,x,station):
    if (x.shape!=(f.n,len(NAMES)) or station.ndim!=2 or len(station)!=f.n or
            not np.isfinite(x).all() or not np.isfinite(station).all()):
        raise ValueError("Incomplete prefix features")
    core=features(f,r,t)[0]
    raw=np.column_stack((core,station,x[:,:len(RAW)]))
    contrast=x[:,len(RAW):]
    full=np.column_stack((raw,contrast))
    return dict(P15=full,posterior=core,raw=raw,contrast=np.column_stack((core,contrast)),sign=full)


@dataclass
class Probe:
    tree: object
    view: str

    def predict(self,f,x):
        if self.tree is None:
            coef=np.zeros(f.n)
        else:
            coef=.5*np.clip(self.tree.predict(x[self.view]),-1.,1.)
        return warp(f,coef),coef


def fit(f,r,t,x,y,w,view,alert=True):
    if view not in VIEWS:
        raise ValueError("Unknown view")
    y,w,r=map(f.vector,(y,w,r))
    if (w<=0.).any():
        raise ValueError("Nonpositive weights")
    d=probe_size(f,r,t,alert)
    sign=view=="sign"
    nominal=expected(f,r,d,sign)
    response=observed(y,r,d,sign)-nominal
    loading=expected(warp(f,1.),r,d,sign)-nominal
    if loading.min()< -1.e-6:
        raise ArithmeticError("Inconsistent warp direction")
    # Rows of zero movement or effectively zero leverage do not inform theta.
    keep=(d>1.e-9)&(loading>1.e-7)
    if not keep.any():
        return Probe(None,view)
    size=loading[keep]
    weights=w[keep]*d[keep]*size**2
    targets=response[keep]/size
    tree=HistGradientBoostingRegressor(loss="squared_error",learning_rate=.07,
        max_iter=80,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=1.,
        early_stopping=False,random_state=3175)
    tree.fit(x[view][keep],targets,sample_weight=weights/weights.mean())
    return Probe(tree,view)
