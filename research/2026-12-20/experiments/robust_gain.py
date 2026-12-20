"""P26. Certify a deterministic mixture for two worst-profile MAE gains."""
from dataclasses import dataclass

import numpy as np

from experiments.price_frontier import game
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.surplus_rule import floor


def adverse(grid,idx,weight,mass,value,kind):
    """An adverse size profile for a ratio, with denominators independent of action."""
    if kind not in ("all","row","endpoints"):
        raise ValueError("Invalid multiplicity class")
    num = np.bincount(idx,weights=weight*value,minlength=len(grid))
    den = np.bincount(idx,weights=weight*mass,minlength=len(grid))
    if den.sum()<=0. or (num[den==0.]!=0.).any():
        raise ValueError("Undefined risk")
    if kind=="row":
        return float(num.sum()/den.sum()),weight/den.sum()
    ratio = num.sum()/den.sum()
    inv = grid[0]/grid
    if kind=="endpoints":
        alt = np.dot(inv,num)/np.dot(inv,den)
        if alt>ratio:
            return float(alt),weight*inv[idx]/np.dot(inv,den)
        return float(ratio),weight/den.sum()
    ratios = grid[:-1]/grid[1:]
    for _ in range(100):
        # Backward recurrence, then recover the maximizing weights.
        pay = num-ratio*den
        chain = np.ones(len(grid))
        v = pay[-1]
        for j in range(len(grid)-2,-1,-1):
            c = ratios[j] if v<=0. else 1.
            chain[j+1] = c
            v = pay[j]+c*v
        scale = np.cumprod(chain)
        normal = np.dot(scale,den)
        update = np.dot(scale,num)/normal
        if abs(update-ratio)<=1.e-13*max(1.,abs(update)):
            return float(update),weight*scale[idx]/normal
        ratio = update
    raise ArithmeticError("Multiplicity profile did not converge")


def allowed(x,t,mode):
    if mode=="open":
        return x
    if mode not in ("up","two"):
        raise ValueError("Unknown protection")
    r = x[:,0]
    lo = r if mode=="up" else floor(r,t)
    return x.clip(lo[:,None],ceiling(r,t)[:,None])


def action(x,weights,t,mode):
    x,weights = np.asarray(x,float),np.asarray(weights,float)
    if (x.ndim!=2 or weights.shape!=(x.shape[1],) or not weights.size
            or not np.isfinite(x).all() or not np.isfinite(weights).all()
            or weights.min()<0. or abs(weights.sum()-1.)>1.e-9):
        raise ValueError("Invalid decision bank or weights")
    z = allowed(x,t,mode)
    # Form an increment to preserve the reference exactly when no movement is possible.
    r = x[:,0]
    step = np.einsum("nd,d->n",z-r[:,None],weights)
    result = r+step
    if mode!="open":
        result = result.clip(r if mode=="up" else floor(r,t),ceiling(r,t))
    return result


class Law:
    """A mixture of empirical point masses and histogram densities."""
    def __init__(self,f,t,y,w,size,observed=.5):
        self.y,w,size = map(f.vector,(y,w,size))
        if (not np.isfinite(t) or not 0.<=observed<=1. or (size<=0.).any()
                or (w<0.).any() or not np.isfinite(w.sum()) or w.sum()<=0.):
            raise ValueError("Invalid weights or calibration law")
        self.t,self.w,self.obs,self.f = float(t),w/w.sum(),observed,f
        self.grid,self.idx = np.unique(size,return_inverse=True)
        self.flip = UniformBins(f.p[:,::-1],-f.lower-f.k*f.width,f.width)
        self.q = self.flip.prob(-t)
        self.zero = self.flip.integral(-t)
        self.h = (self.y>=t)
        self.mass = (np.ones(f.n),observed*self.h+(1.-observed)*self.q)
        self.prior = np.dot(self.w,self.mass[1])

    def losses(self,z):
        """Per row MAE and unnormalized high error, relative to the constant T."""
        f,v,y,t = self.f,self.obs,self.y,self.t
        e = np.abs(z-y)-np.abs(t-y)
        a = v*e+(1.-v)*(2.*(f.integral(z)-f.integral(t))-(z-t))
        b = self.q*np.abs(z-t)+2.*(self.flip.integral(-np.maximum(z,t))-self.zero)
        b = np.where(self.q==0.,0.,b)
        return a,v*e*self.h+(1.-v)*b

    def slopes(self,z):
        v = self.obs
        e = np.sign(z-self.y)
        a = v*e+(1.-v)*(2.*self.f.prob(z)-1.)
        b = np.where(z<=self.t,-self.q,self.q-2.*self.flip.prob(-z))
        return a,v*e*self.h+(1.-v)*b


class Gains:
    def __init__(self,law,x,kind="all",mode="open"):
        x = np.asarray(x,float)
        if (x.ndim!=2 or x.shape[0]!=law.f.n or x.shape[1]<1 or not np.isfinite(x).all()
                or kind not in ("all","row","endpoints")):
            raise ValueError("Expected aligned calibration and action rows")
        self.law,self.mode,self.kind = law,mode,kind
        self.r = x[:,0]
        self.moves = allowed(x,law.t,mode)-self.r[:,None]
        self.old = law.losses(self.r)

    def support(self,p):
        m = self.law
        z = self.r+np.einsum("nk,k->n",self.moves,p)
        values,planes = [],[]
        for a,b,s,mass in zip(m.losses(z),self.old,m.slopes(z),m.mass):
            val,scaled = adverse(m.grid,m.idx,m.w,mass,a-b,self.kind)
            gradient = -np.einsum("n,nk->k",scaled*s,self.moves)
            values.append(-val)
            planes.append(gradient-val-np.dot(p,gradient))
        return np.array(values),np.array(planes)


@dataclass
class Decision:
    weights: np.ndarray
    gain: np.ndarray
    score: float
    upper: float
    rounds: int
    missing: bool

    def summary(self):
        return dict(value=self.score,upper=self.upper,gap=self.upper-self.score,
             gain=self.gain[0],high_gain=self.gain[1],rounds=self.rounds,
             active=int((self.weights>1.e-9).sum()),abstain=self.score<=0.,missing=self.missing)


def optimize(problem,limit=80,atol=1.e-5,rtol=.002):
    """Solve the cutting-plane game. Every dual distribution yields a valid upper bound."""
    if not isinstance(limit,int) or limit<1 or min(atol,rtol)<0. or not np.isfinite([atol,rtol]).all():
        raise ValueError("Invalid optimization controls")
    d = problem.moves.shape[1]
    p = np.zeros(d)
    p[0] = 1.
    empty = problem.law.prior<=0.
    result = Decision(p.copy(),np.zeros(2),0.,np.nan,0,empty)
    if empty:
        return result
    cuts = []
    for i in range(limit):
        gains,tangent = problem.support(p)
        a,b = gains
        if min(a,b)>0.:
            score = np.sqrt(a*b)
            if score>result.score:
                result.score,result.weights,result.gain = score,p.copy(),gains
            lam = np.sqrt(b/a)
        elif a<0. and b>0.:
            lam = np.sqrt(2.*b/-a)
        elif b<0. and a>0.:
            lam = np.sqrt(-b/(2.*a))
        elif a==0. and b>0.:
            lam = 1.e3
        elif b==0. and a>0.:
            lam = 1.e-3
        else:
            lam = 5.
        lam = np.clip(lam,.001,1.e3)
        cuts.append(.5*(lam*tangent[0]+tangent[1]/lam))
        _,p,_,upper = game(cuts)
        result.upper = min(upper,result.upper) if result.rounds else upper
        result.rounds = i+1
        if result.upper<result.score-1.e-8:
            raise ArithmeticError("Inconsistent primal and dual gains")
        if result.upper-result.score<=atol+rtol*result.score:
            break
    return result
