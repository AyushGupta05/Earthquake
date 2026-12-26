"""P47. Interpolate two candidate forecasts using a high-label density ratio."""
import numpy as np

from experiments.projection import UniformBins


NAMES = ("P47","P47_half","P47_twice","P47_four","P47_sqrt","P47_square",
         "P47_up","P47_label","P47_pool","P47_tail","P47_raw",
         "P47_fixed25","P47_fixed50","P47_fixed75","P47_binary")


def probability(mass,t):
    f = UniformBins(mass)
    grid = f.lower+f.width*(np.arange(f.k)+1.)
    return np.einsum("ij,j->i",f.p,((grid-t)/f.width).clip(0.,1.)).clip(0.,1.)


def rate(fold,high):
    high,fold = np.asarray(high),np.asarray(fold)
    if (fold.ndim!=1 or high.shape!=fold.shape or high.dtype!=bool or
        not np.issubdtype(fold.dtype,np.integer) or np.unique(fold).size<2):
        raise ValueError("Separate folds and aligned binary tail labels required")
    _,ix,n = np.unique(fold,return_inverse=True,return_counts=True)
    total = np.bincount(ix,weights=high)
    return ((high.sum()-total)/(len(high)-n))[ix]


def fractions(q,p):
    q,p = np.asarray(q,dtype=float),np.asarray(p,dtype=float)
    if (q.shape!=p.shape or not q.size or not np.isfinite([p,q]).all() or
        p.min()<0. or p.max()>1. or q.min()<0. or q.max()>1.):
        raise ValueError("Need aligned posterior probabilities and prior rates")
    ratio = np.divide(p,q,out=np.ones_like(q),where=q>0.)
    valid = (p>0.)&(q>0.)
    def gate(x):
        return np.where(valid,(1.-x).clip(0.,1.),0.)
    return dict(P47=gate(ratio),P47_half=gate(.5*ratio),P47_twice=gate(2.*ratio),
                P47_four=gate(4.*ratio),P47_sqrt=gate(np.sqrt(ratio)),
                P47_square=np.divide(q,p+q,out=np.zeros_like(q),where=valid),
                P47_binary=(valid&(q>p)).astype(float))


def decisions(p,q,u,v,site,pool,high,raw):
    gates = fractions(q,p)
    g = gates["P47"]
    u,v,site,pool,high,raw = [np.asarray(a,float) for a in (u,v,site,pool,high,raw)]
    if any(a.shape!=g.shape or not np.isfinite(a).all() for a in (u,v,site,pool,high,raw)):
        raise ValueError("Missing expert forecasts")
    out = {key:u+value*(v-u) for key,value in gates.items()}
    out.update(P47_up=u+g*np.maximum(v-u,0.),P47_label=site+g*(v-site),
               P47_pool=pool+g*(v-pool),P47_tail=u+g*(high-u),P47_raw=u+g*(raw-u))
    for k in (25,50,75):
        out["P47_fixed"+str(k)]=u+(k/100.)*(v-u)
    return {k:out[k] for k in NAMES}
