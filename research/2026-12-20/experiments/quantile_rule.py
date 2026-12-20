"""A one-deadline rank-robust forecaster from a small table of marginal prices."""
from dataclasses import dataclass
import numpy as np
import torch

from experiments.confirm import RHO
from experiments.projection import UniformBins
from experiments.quantile_budget import Policy,fit


def prices(n=24):
    if not isinstance(n,int) or n<2:
        raise ValueError("At least two positive price levels")
    grid=np.arange(1,n+1,dtype=float)**2/n**2
    return np.r_[-grid[-2::-1],0.,grid]


def ceiling(r,t,alert=True):
    """Move only strictly below the protected boundaries, never out of the rounding band."""
    if not np.isfinite(t) or not np.isfinite(r).all() or (alert and t<=4.):
        raise ValueError("Invalid threshold or forecast")
    if not alert:
        return r+.95*np.maximum(t-r,0.)
    upper=np.where(r<3.95,3.95,t-.05)
    return r+.9*np.maximum(upper-r,0.)


def score(f,t):
    """Unstressed survival, used for its ordering. Sum from the right for numerical stability."""
    u=(t-f.lower)/f.width
    w=np.clip(1.+np.arange(f.k)-u,0.,1.)
    return np.round(np.sum(f.p*w,axis=1).clip(0.,1.),12)


def _levels(c,rho):
    if not np.isfinite(rho) or rho<1:
        raise ValueError("Invalid density ratio")
    p=(1.+c)*.5
    return np.maximum(p/rho,1.-rho*(1.-p)).clip(0.,1.)


def _quantiles(f,levels):
    v=torch.from_numpy(np.broadcast_to(levels,(f.n,len(levels))).copy())
    k=torch.searchsorted(torch.from_numpy(f.cdf),v).numpy().clip(1,f.k)
    ix=f.rows[:,None]
    left=f.cdf[ix,k-1]
    part=(levels-left)/np.maximum(f.p[ix,k-1],1.e-30)
    return f.lower+f.width*(k-1+np.clip(part,0.,1.))


@dataclass
class Calibration:
    score: np.ndarray
    free: np.ndarray
    sizes: np.ndarray
    prices: np.ndarray
    credit: np.ndarray
    cap: np.ndarray
    reference: np.ndarray
    rho: float
    def solve(self,weight,spend=.25,reverse=False):
        if not 0<=spend<=1:
            raise ValueError("Invalid expense fraction")
        w=np.asarray(weight,dtype=float)
        if w.shape!=self.free.shape or not np.isfinite(w).all() or w.min()<=0.:
            raise ValueError("Need positive aligned weights")
        w=w/w.sum()
        budget=float(np.sum(w*self.credit))*spend
        s=1.-self.score if reverse else self.score
        rule,plan=fit(s,self.free,self.sizes,self.prices,w,budget)
        return rule,plan,budget

    def expense(self,move):
        """Minimal cost to achieve the given step under the stepwise CDF assumption."""
        # Negative/zero-cost capacities are fully used in the policies compared here.
        a=np.asarray(move,dtype=float)
        if (a.shape!=self.free.shape or not np.isfinite(a).all() or
                (a<self.free-1.e-9).any() or
                (a>self.cap-self.reference+1.e-9).any()):
            raise ValueError("Step outside paid region")
        before=self.sizes.cumsum(1)-self.sizes
        take=np.clip((a-self.free)[:,None]-before,0.,self.sizes)
        return np.sum(take*self.prices,axis=1)-self.credit


def calibration(f,r,t,alert=True,rho=RHO,n=24):
    if not isinstance(f,UniformBins):
        raise TypeError("Expected a distribution on an ordered grid")
    r=f.vector(r)
    cap=ceiling(r,t,alert)
    grid=prices(n)
    values=_quantiles(f,_levels(grid[:-1],rho))
    knots=np.clip(values,r[:,None],cap[:,None])
    amounts=np.diff(np.column_stack((r,knots,cap)),axis=1)
    if (amounts< -1.e-10).any():
        raise ArithmeticError("Inconsistent quantile ordering")
    amounts=np.maximum(amounts,0.)
    credit=-np.sum(amounts[:,:n]*grid[:n],axis=1)
    free=np.sum(amounts[:,:n],axis=1)
    return Calibration(score(f,t),free,amounts[:,n:],grid[n:],credit,cap,r,rho)


def apply(f,r,t,rule,alert=True,rho=RHO,reverse=False):
    """Only two conditional quantiles per prediction regardless of price resolution."""
    r=f.vector(r)
    if (not isinstance(rule,Policy) or len(rule.threshold)<2 or
            rule.tie.shape!=rule.threshold.shape or not np.isfinite(rule.tie).all() or
            not np.isfinite(rule.threshold).all() or (rule.tie<0.).any() or (rule.tie>1.).any()):
        raise ValueError("Invalid threshold schedule")
    cap=ceiling(r,t,alert)
    s=score(f,t)
    frac=rule.fraction(1.-s if reverse else s)
    length=frac.sum(1)
    n=frac.shape[1]
    idx=np.floor(length).astype(int)
    grid=prices(n)[n-1:]
    def value(j):
        level=_levels(grid[j],rho)
        return np.where(j==n,cap,np.clip(f.quantile(level),r,cap))
    lo=value(idx)
    hi=value(np.minimum(idx+1,n))
    if not np.allclose(frac,np.clip(length[:,None]-np.arange(n),0.,1.),rtol=0.,atol=1.e-9):
        raise ValueError("Schedule not ordered in price")
    return np.clip(lo+(length-idx)*(hi-lo),r,cap)


def calibrated_rule(evidence,weight,spend=.25,uniform=False):
    """Fractional knapsack assuming the scores are correct probabilities."""
    w=np.array(weight,dtype=float,copy=True)
    if (w.shape!=evidence.free.shape or not np.isfinite(w).all() or w.min()<=0
            or not 0.<=spend<=1.):
        raise ValueError("Invalid controls")
    w/=w.sum()
    budget=float(np.sum(w*evidence.credit))*spend
    x=evidence.sizes*w[:,None]
    s=np.ones_like(evidence.score) if uniform else evidence.score
    rows,cols=np.nonzero((x>0.)&(s>0.)[:,None])
    if not len(rows) or budget<=0.:
        return 2./evidence.prices[0],0.
    efficiency=s[rows]/evidence.prices[cols]
    costs=x[rows,cols]*evidence.prices[cols]
    order=np.argsort(-efficiency,kind="stable")
    k=np.searchsorted(costs[order].cumsum(),budget)
    if k==len(order):
        return 0.,0.
    threshold=efficiency[order[k]]
    left=budget-costs[efficiency>threshold].sum()
    tie=left/costs[efficiency==threshold].sum()
    return float(threshold),float(np.clip(tie,0.,1.))


def calibrated_fraction(evidence,model,uniform=False):
    threshold,tie=model
    s=np.ones_like(evidence.score) if uniform else evidence.score
    eff=s[:,None]/evidence.prices
    return np.where(eff==threshold,tie,eff>threshold)
