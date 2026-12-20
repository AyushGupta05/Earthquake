"""P32. Simultaneous MAE, high-label MAE and upper-error tail improvements."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import linprog

from experiments.price_frontier import game,simplex
from experiments.robust_gain import adverse,Gains

SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache/profile_stops"+(".dylib" if sys.platform=="darwin" else ".so"))
INTEGER = np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags="C_CONTIGUOUS")
VECTOR = np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags="C_CONTIGUOUS")


def build():
    LIB.parent.mkdir(exist_ok=True,parents=True)
    subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-Wall","-Wextra",
                    str(SOURCE),"-o",str(LIB)],check=True)


@lru_cache
def scanner():
    if not LIB.exists() or LIB.stat().st_mtime<SOURCE.stat().st_mtime:
        raise RuntimeError("Build using python -m experiments.profile_stops")
    f = ct.CDLL(str(LIB.resolve())).profiled_stop
    f.argtypes = [ct.c_int]*3+[INTEGER]+[VECTOR]*6
    f.restype = ct.c_int
    return f


def array(x):
    a = np.ascontiguousarray(x,dtype=np.float64)
    if a.ndim!=1 or not 0<len(a)<2**29 or not np.isfinite(a).all():
        raise ValueError("Expected a finite vector")
    return a


class Stops:
    """Use labels and selection weights only, including for the reference band."""
    def __init__(self,ref,weight,sizes,alpha=.95,beta=.99):
        err,w,s = map(array,(ref,weight,sizes))
        if (not 0.<alpha<=beta<1. or w.shape!=s.shape or s.shape!=err.shape or
                (err<0.).any() or (s<=0.).any() or (w<=0.).any() or not np.isfinite(w.sum())):
            raise ValueError("Check stop losses, weights, quantiles and sizes")
        self.err,self.w = err,w/w.sum()
        self.factor = 1.-alpha
        self.grid,idx = np.unique(s,return_inverse=True)
        self.ix = np.ascontiguousarray(idx,dtype=np.int32)
        self.min_mass = np.dot(self.w,s.min()/s)
        e = np.unique(err)
        ones = np.ones_like(err)
        def find(q,sign):
            a,b = 0,len(e)-1
            while a<b:
                j = (a+b)//2
                cdf = sign*(err<=e[j]).astype(float)
                v = adverse(self.grid,idx,self.w,ones,cdf,"all")[0]
                if sign*v>=q:
                    b = j
                else:
                    a = j+1
            return a
        lo,hi = find(alpha,1.),find(beta,-1.)
        self.knots = np.ascontiguousarray(e[max(lo-1,0):hi+2][::-1])
        self.lo,self.hi = self.knots[-1],self.knots[0]

    def evaluate(self,loss):
        a = array(loss)
        if a.shape!=self.err.shape or (a<0.).any():
            raise ValueError("Incomplete candidate errors")
        out = np.zeros(4)
        rc = scanner()(len(a),len(self.grid),len(self.knots),self.ix,self.w,self.grid,
                         self.err,a,self.knots,out)
        if rc or not np.isfinite(out).all():
            raise ArithmeticError("Profile sweep failed, code "+str(rc))
        h,value,upper,_ = out
        delta = np.maximum(a-h,0.)-np.maximum(self.err-h,0.)
        risk,weights = adverse(self.grid,self.ix,self.w,np.ones_like(a),delta,"all")
        if not abs(value-risk)<2.e-10 or risk>upper+2.e-10 or h not in self.knots:
            raise ArithmeticError("Sweep and direct signed profile disagree")
        # The feasible profile at h yields a valid supporting plane. Keep any
        # numerical separation slack separate in the incumbent value.
        return (-max(risk,upper)/self.factor,-risk/self.factor,h,weights/self.factor)


class Triple:
    def __init__(self,law,x,size,mode="two",kind="all",stops=None):
        if kind not in ("row","all"):
            raise ValueError("Expected either uniform rows or the full profile class")
        self.two = Gains(law,x,kind,mode)
        self.law,self.moves,self.r = law,self.two.moves,self.two.r
        s = np.ones_like(law.y) if kind=="row" else array(size)
        if s.shape!=law.y.shape or (kind=="all" and not np.array_equal(s,law.grid[law.idx])):
            raise ValueError("Mismatched sensor counts")
        if stops is None:
            stops = Stops(abs(self.r-law.y),law.w,s)
        else:
            sizes,idx = np.unique(s,return_inverse=True)
            if (not np.array_equal(stops.err,abs(self.r-law.y)) or
                    not np.allclose(stops.w,law.w,rtol=1.e-12,atol=1.e-15) or
                    not np.array_equal(stops.grid,sizes) or not np.array_equal(stops.ix,idx)):
                raise ValueError("Incompatible stop-loss problem")
        self.stops = stops

    def support(self,p):
        v,a = self.two.support(p)
        signed = self.r+np.einsum("ij,j->i",self.moves,p)-self.law.y
        loss = abs(signed)
        gain,up,h,w = self.stops.evaluate(loss)
        derivative = np.sign(signed)*(loss>h)
        slope = -np.einsum("i,ij->j",derivative*w,self.moves)
        return np.r_[v,gain],np.vstack((a,up+slope-np.dot(slope,p)))


@dataclass
class Plan:
    weights: np.ndarray
    gains: np.ndarray
    score: float = 0.
    upper: float = np.inf
    rounds: int = 0
    backup: int = 0

    def summary(self):
        return dict(score=self.score,upper=self.upper,gap=self.upper-self.score,
                    mean_gain=self.gains[0],tail_gain=self.gains[1],stop_gain=self.gains[2],
                    active=int((self.weights>1.e-9).sum()),rounds=self.rounds,
                    abstain=self.score==0.,backup=self.backup)


def geometry(gains,powers):
    x = np.asarray(gains,float)
    u = np.asarray(powers,float)
    if (u.shape!=x.shape or x.ndim!=1 or not x.size or not np.isfinite([x,u]).all()
            or (u<=0.).any() or abs(u.sum()-1.)>1.e-10):
        raise ValueError("Need positive powers that add up to one")
    u = u/u.sum()
    value = np.exp(np.dot(np.log(x),u)) if x.min()>0. else 0.
    # Positive scales with weighted product one support the entire feasible
    # set. At infeasible points prioritize an offending coordinate.
    safe = np.maximum(x,1.e-9)
    if (x<0.).any():
        threshold = x.min()
        safe = np.maximum(safe,1.e-5)
        safe[x==threshold] = 1.e-10
    scale = np.exp(np.dot(np.log(safe),u))/safe
    return value,u*scale


def rescaled(cuts):
    """Solve the transposed game with one scale per cut. Evaluate the dual
    in original units, so even an imperfect optimizer returns a valid bound.
    """
    a = np.asarray(cuts,float)
    if a.ndim!=2 or not a.size or not np.isfinite(a).all():
        raise ValueError("Need finite nonempty cuts")
    m,n = a.shape
    scale = np.maximum(1.e-9,np.max(abs(a),axis=1))
    unit = float(np.median(scale))
    mat = np.column_stack((-a/scale[:,None],unit/scale))
    for method in ("highs-ds","highs-ipm"):
        fit = linprog(np.r_[np.zeros(n),-1.],A_ub=mat,b_ub=np.zeros(m),
            A_eq=np.r_[np.ones(n),0.][None,:],b_eq=[1.],
            bounds=[(0.,1.)]*n+[(None,None)],method=method,options={"presolve":False})
        if fit.success:
            p = simplex(fit.x[:-1])
            # Bound constraints on p may affect the dual optimum, but
            # every normalized nonnegative combination still bounds it.
            w = simplex(-fit.ineqlin.marginals/scale)
            upper = float(np.max(np.sum(a*w[:,None],axis=0)))
            lower = float(np.min(np.sum(a*p,axis=1)))
            if upper>=lower-1.e-8:
                return p,upper
    raise ArithmeticError("Both rescaled game solvers failed")


def optimize(problem,powers=(1/3,1/3,1/3),limit=80,atol=1.e-5,rtol=.002):
    if not isinstance(limit,int) or limit<1 or min(atol,rtol)<0. or not np.isfinite([atol,rtol]).all():
        raise ValueError("Invalid numerical settings")
    d = problem.moves.shape[1]
    p = np.zeros(d)
    p[0] = 1.
    best = Plan(p.copy(),np.zeros(3))
    if problem.law.prior<=0.:
        best.upper = np.nan
        return best
    cuts = []
    for it in range(limit):
        v,c = problem.support(p)
        score,coeff = geometry(v,powers)
        if score>best.score:
            best.gains,best.weights,best.score = v,p.copy(),score
        cuts.append(np.einsum("i,ij->j",coeff,c))
        try:
            _,p,_,upper = game(cuts)
        except ArithmeticError:
            p,upper = rescaled(cuts)
            best.backup += 1
        best.upper,best.rounds = min(upper,best.upper),it+1
        if best.upper<best.score-1.e-8:
            raise ArithmeticError("Supporting cut inconsistent with feasible score")
        if best.upper-best.score<=atol+rtol*best.score:
            break
    return best


if __name__=="__main__":
    build()
