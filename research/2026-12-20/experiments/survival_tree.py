"""P72. Direct tail integration and one-coordinate smoothing of the P58/P69 probe."""
import numpy as np

from experiments.compact import decision,select
from experiments.landmark import inner
from experiments.probe import design,warp
from experiments.projection import UniformBins
from experiments.station_trees import Forest,pack


EPS = 32.*float(np.finfo("f4").eps)
COL = 8
REFITS = ("direct","omit","resolved")
MODES = {"old":"old","direct":"direct","omit":"omit","resolved":"resolved","P72":"resolved"}


def upper(f,t):
    """Survival by direct integration of the upper pieces, in float64."""
    if not np.isfinite(t):
        raise ValueError("Finite threshold required")
    z = np.clip((t-f.lower)/f.width,0.,f.k)
    part = np.clip(np.arange(1,f.k+1,dtype=float)-z,0.,1.)
    return np.einsum("ij,j->i",f.p,part).clip(0.,1.)


def encode(s,mode):
    if mode=="direct":
        return s
    if mode=="omit":
        return np.zeros_like(s)
    if mode=="resolved":
        return np.clip(s-EPS,0.,1.-2.*EPS)
    raise ValueError("Unknown survival rule")


def boundary(tree):
    if tree is None:
        return np.empty(0)
    v = tree.nodes[tree.nodes[:,0]==COL,1]
    return np.unique(v[(v>=0.)&(v<1.-2.*EPS)])


def average(tree,x,s,knots):
    """Exact integral of the original tree score over a common one-dimensional offset.

    Apply the very same displacement at every occurrence of the feature, including
    multiple tests along one path. Only intervals between successive splits matter.
    """
    s = np.asarray(s,float)
    if (s.shape!=(len(x),) or not np.isfinite(s).all() or (s<0.).any() or (s>1.).any()
           or x.ndim!=2 or x.shape[1]<=COL):
        raise ValueError("Expected aligned tail probabilities")
    if tree is None:
        return np.zeros(len(x))
    if not np.array_equal(knots,boundary(tree)):
        raise ValueError("Tree cutoffs changed")
    h = EPS/2.
    # Work in the shifted coordinate before clipping. The left interval includes
    # every cut with value zero when the original feature is rounded to zero.
    c = s-EPS
    a = np.searchsorted(knots,c-h,side="right")
    b = np.searchsorted(knots,c+h,side="left")
    order = np.repeat(np.arange(len(c)),b-a+1)
    first = (b-a+1).cumsum()-(b-a+1)
    k = (a-first)[order]+np.arange(len(order))
    bounds = np.r_[-np.inf,knots,np.inf]
    lower = np.maximum(-h,bounds[k]-c[order])
    upper = np.minimum(h,bounds[k+1]-c[order])
    # Right endpoint as representative because tree tests are <=. For a cut
    # ending an interval use that exact floating-point value, never a rounded
    # interpolation that could fall into its right neighbor.
    z = np.minimum(c[order]+h,bounds[k+1])
    data = np.array(x[order],dtype=float,copy=True)
    data[:,COL] = np.clip(z,0.,1.-2.*EPS)
    width = (upper-lower)/EPS
    if (width<0.).any() or abs(np.bincount(order,weights=width)-1.).max()>1.e-10:
        raise ArithmeticError("Uncovered survival interval")
    return np.bincount(order,weights=width*tree.predict(data))


def fit(pool,r,t,y,w,seq,station,spec):
    # Match the existing calibration precision. The cohort and weights are fixed.
    f = UniformBins(pool.astype("f4"))
    x = design(f,r,t,spec,station)["P15"]
    s = upper(f,t)
    result = {}
    for mode in REFITS:
        data = x.copy()
        data[:,COL] = encode(s,mode)
        tree,_,held = inner(f,r,t,{"P15":data},y,w,seq)
        law = UniformBins(.5*(f.p+held.p))
        result[mode] = dict(probe=pack(tree.tree),choice=select(law,held,r,t,y,w))
    return result


class Revision:
    def __init__(self,episode,meta,fast):
        self.t = episode.t
        self.tree = {"old":episode.tree}
        self.choice = {"old":episode.choice}
        for mode in REFITS:
            record = meta[mode]
            self.tree[mode] = None if record["probe"] is None else Forest(record["probe"],fast)
            self.choice[mode] = record["choice"]
        self.cuts = boundary(self.tree["resolved"])

    def correction(self,mode,x,s):
        key = MODES[mode]
        tree = self.tree[key]
        if tree is None:
            return np.zeros(len(x))
        if mode=="P72":
            return average(tree,x,s,self.cuts)
        if mode=="old":
            return tree.predict(x)
        z = x.copy()
        z[:,COL] = encode(s,mode)
        return tree.predict(z)

    def apply(self,pool,r,station,spec,anchor,g,modes=None):
        r = np.asarray(r,float)
        f = UniformBins(pool)
        if not 0.<=g<=1. or np.shape(anchor)!=r.shape or not np.isfinite(anchor).all():
            raise ValueError("Invalid endpoint or fraction")
        x = design(f,r,self.t,spec,station)["P15"]
        s = upper(f,self.t)
        out = {}
        for mode in MODES if modes is None else modes:
            raw = self.correction(mode,x,s)
            dist = warp(f,.5*np.clip(raw,-1.,1.))
            v = decision(dist,r,self.t,self.choice[MODES[mode]])
            out[mode] = anchor+g*(v-anchor)
            if not np.isfinite(out[mode]).all():
                raise ArithmeticError("Invalid revised forecast")
        return out,x,s


def switches(tree,a,b):
    """First branch disagreement within each constituent tree."""
    if tree is None:
        return 0,0
    changes,tail = 0,0
    for index in tree.root:
        while True:
            feature,cut,left,right = tree.table[index]
            if feature<0:
                break
            choose_left = a[feature]<=cut
            if choose_left!=(b[feature]<=cut):
                changes += 1
                tail += int(feature==COL)
                break
            index = left if choose_left else right
    return changes,tail
