"""Robust conditional high-label MAE improvement with an uncertain denominator.

For a proposed gain g, the adversary fills the lowest part of the true tail
first. Its choice of *how much* mass to put in that tail depends on the action.
The reference-error cost separately uses the adversely shifted CDF.
"""
from dataclasses import dataclass

import numpy as np

from experiments.dominance import Dominance
from experiments.pricing import guarded_cap
from experiments.stoploss import normal_weights


@dataclass
class FractionalFit:
    gain: float
    price: float
    minimum: float
    budget: float
    cost: float
    lower: float
    upper: float
    iterations: int
    converged: bool


class Conditional:
    def __init__(self, cdf, ref, threshold, rho):
        if not np.isscalar(rho) or not np.isfinite(rho) or rho<=1:
            raise ValueError("Need one nontrivial density-ratio radius")
        self.base = model = Dominance(cdf,ref,threshold,rho)
        self.f, self.r, self.t = cdf,model.r,model.t
        self.cap = np.minimum(model.cap,guarded_cap(model.r))
        self.rho = float(rho)
        self.gap = rho-1./rho
        self.c = cdf.prob(model.t).clip(0.,1.)
        self.int_t = cdf.integral(self.t)
        self.p = 1.-self.c
        self.low = np.maximum(self.p/rho,1-rho*self.c)
        self.high = np.minimum(self.p*rho,1-self.c/rho)
        self.b0 = ((self.low-self.p/rho)/self.gap).clip(0.,self.p)
        self.b1 = ((self.high-self.p/rho)/self.gap).clip(self.b0,self.p)
        self.x0 = np.maximum(self.t,cdf.quantile((self.c+self.b0).clip(0.,1.)))
        self.x1 = np.maximum(self.x0,cdf.quantile((self.c+self.b1).clip(0.,1.)))

    def benefit(self, action, gain):
        """Per-row inf E_Q[(|r-Y|-|a-Y|-gain) 1{Y>=T}], and attaining tail mass."""
        a = self.f.vector(action)
        g = self.f.vector(gain)
        if ((a<self.r)|(a>self.cap)|(g<0)).any():
            raise ValueError("Bad fractional program query")
        d = a-self.r
        # The sign of S-g changes at (r+a+g)/2 unless d<=g, when
        # filling as much tail as possible is always optimal.
        x = ((a+self.r+g)*.5).clip(self.x0,self.x1)
        x = np.where(d<=g, self.x1, x)
        b = (self.f.prob(x)-self.c).clip(self.b0,self.b1)
        high = self.p/self.rho + self.gap*b
        top = np.where(self.r<self.t,np.maximum(a,self.t),self.t)
        v = np.minimum(top,x)
        def area(y):
            return np.maximum(0., self.f.integral(y)-self.int_t - self.c*(y-self.t))
        value = high*(d-g) - 2*(area(top)/self.rho+self.gap*(area(v)+b*(top-v)))
        return value, high

    def cost(self,a):
        return 2.*(self.base.area(a)-self.base.ur)-(a-self.r)

    def act(self, gain, price, iterations=33):
        """Minimize worst MAE excess minus price times the robust fractional score."""
        if (not np.isfinite([gain,price]).all() or min(gain,price)<0
                or iterations<1 or not np.isscalar(price) or not np.isscalar(gain)):
            raise ValueError("Invalid price or trial gain")
        r,t,k = self.r,self.t,price
        top = np.maximum(r,np.minimum(self.cap,t))
        cross = r+gain
        # Below t the worst-case high-label benefit is piecewise linear, with
        # slopes high then low. Clip the kink to the interval of the two roots.
        def inverse(mass):
            return self.base.quantile(.5*(1+k*mass)).clip(r,top)
        out = cross.clip(inverse(self.low), inverse(self.high))
        mass = np.where(cross<=t,self.low,self.high)
        rows = np.flatnonzero((self.cap>t)&(r<t)&(2*self.base.cut-1<k*mass))
        if not len(rows):
            return out
        # Above t the derivative depends on CDF values at the action and at
        # the indifference point. Use the right derivative at the kink.
        f,c,rr = self.f,self.c[rows],r[rows]
        b0,b1,p = self.b0[rows],self.b1[rows],self.p[rows]
        def prob(x):
            h,frac = f._position(x)
            return (f.cdf[rows,h]+f.p[rows,h]*frac).clip(0.,1.)
        def derivative(a):
            q = prob(a)
            raw = (prob(.5*(rr+a+gain))-c).clip(b0,b1)
            b = np.where(a<rr+gain,b1,raw)
            z = np.maximum(0.,q-c)
            s = (p-2*z)/self.rho + self.gap*(b-2*np.minimum(z,b))
            u = np.minimum(self.rho*q,1.-(1.-q)/self.rho)
            return 2*u-1-k*s
        lo,hi = t[rows],self.cap[rows]
        lo = np.where(derivative(hi)<=0,hi,lo)
        for _ in range(iterations):
            mid = (lo+hi)*.5
            more = derivative(mid)<0
            lo,hi = np.where(more,mid,lo),np.where(more,hi,mid)
        out[rows] = .5*(lo+hi)
        return out

    def guaranteed(self, a, weight, steps=40):
        """Worst conditional saving of a fixed act, independent of fitting."""
        w = normal_weights(weight,len(self.r))
        if np.sum(w*self.low) <= 0:
            raise ValueError("No positive modeled high-label probability")
        lo,hi = 0.,float(np.max(a-self.r))
        for _ in range(steps):
            mid = .5*(lo+hi)
            v,_ = self.benefit(a,mid)
            if np.sum(w*v)>=0:
                lo = mid
            else:
                hi = mid
        return lo

    def fit(self, weight, spend=.25, tol=2.e-6, limit=13, price_steps=22):
        """Solve the fractional program. Report a numerical primal/dual bracket.

        For a feasible solution, its fractional residual bounds the optimal
        residual from below. A priced minimizer gives a dual upper bound.
        Inverting those two bounds only needs the minimum and maximum total
        tail probabilities. All reported bounds are numerical.
        """
        w = normal_weights(weight,len(self.r))
        low,high = float(np.sum(w*self.low)),float(np.sum(w*self.high))
        if not (0<spend<=1 and low>0 and limit>0 and price_steps>0 and tol>0):
            raise ValueError("Invalid problem or no high-label support")
        def avg(a):
            return float(np.sum(w*a))
        minimum = avg(self.cost(self.act(0.,0.)))
        budget = minimum*(1-spend)
        if minimum>1.e-10:
            raise ArithmeticError("Reference lost feasibility")
        if minimum>=-1.e-13:
            # Zero estimated headroom. Other points on a flat minimum may
            # exist. Do not claim a positive certificate or a tight bound.
            return FractionalFit(0.,0.,minimum,budget,minimum,0.,float(np.max(self.cap-self.r)),0,False)
        lb,ub = 0.,float(np.max(self.cap-self.r))
        gain = 0.
        best = None
        for it in range(1,limit+1):
            def cost(k):
                return avg(self.cost(self.act(gain,k)))
            left,right = 0.,1.
            while right < 2.**23 and cost(right)<=budget:
                left,right = right,2*right
            if cost(right)<=budget:
                left = right
            else:
                for _ in range(price_steps):
                    mid = .5*(left+right)
                    if cost(mid)<=budget:
                        left = mid
                    else:
                        right = mid
            action = self.act(gain,left)
            c = avg(self.cost(action))
            v,mass = self.benefit(action,gain)
            residual = avg(v)
            # right>0 is a dual price, even for a zero primal price.
            alt = self.act(gain,right)
            dual = avg(self.benefit(alt,gain)[0]) + (budget-avg(self.cost(alt)))/right
            found = gain+residual/(high if residual>=0 else low)
            if best is None or found>lb:
                best = (gain,left,c)
            lb = max(lb,found)
            ub = min(ub,gain+dual/(low if dual>=0 else high))
            if ub<lb-2.e-7 or c>budget+1.e-10:
                raise ArithmeticError("Bad numerical bracket")
            if ub-lb<=tol:
                break
            trial = gain+residual/avg(mass)
            gain = trial if lb+1.e-10<trial<ub-1.e-10 else .5*(lb+ub)
        return FractionalFit(best[0],best[1],minimum,budget,best[2],lb,max(ub,lb),it,ub-lb<=tol)
