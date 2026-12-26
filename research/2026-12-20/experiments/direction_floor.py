"""Sharp prices for protected upward movements. See docs/direction-floor.md.

All inversion, plateau and feasibility decisions use the exact dyadic inputs.
Floating arrays are used for applying a decision and for the independent LPs.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from math import ceil

import numpy as np


TOL = 5.e-12


def loss(v,z):
    return v-2.*np.minimum(v,z)


@dataclass(frozen=True)
class Converter:
    floor: float
    weight: float
    pivot: float

    def apply(self,v):
        x=np.asarray(v,dtype=float)
        if not np.isfinite(x).all() or np.any(x<0.) or np.any(x>1.):
            raise ValueError("Invalid normalized auxiliary forecast")
        return np.clip(self.weight*x+(1.-self.weight)*self.pivot,self.floor,1.)


class Credit(float):
    """Float-facing endpoint which retains its exact value when passed back."""
    def __new__(cls,value):
        obj=super().__new__(cls,value)
        obj.exact=value
        return obj


def _q(x):
    if isinstance(x,Credit):
        return x.exact
    return x if isinstance(x,Fraction) else Fraction(float(x))


def _integers(x):
    """Scale finite nonnegative binary64 inputs to a common power-of-two unit."""
    mantissa,e=np.frexp(x)
    mantissa=np.ldexp(mantissa,53).astype(np.int64)
    low=min(0,int(e.min())-53)
    return (int(m)<<int(k) for m,k in zip(mantissa,e-53-low)),1<<(-low)


def _down(r):
    x=float(r)
    return float(np.nextafter(x,0.)) if _q(x)>r else x


class Market:
    """Piecewise survival with integer cumulative mass and integrated area."""

    def __init__(self,z,weight,*,original=None):
        z,p=np.asarray(z,dtype=float),np.asarray(weight,dtype=float)
        if (z.ndim!=1 or z.shape!=p.shape or not z.size or not np.isfinite(z).all()
                or not np.isfinite(p).all() or np.any(p<0.) or not p.max()>0.
                or z.min()<0. or z.max()>1.):
            raise ValueError("Need finite nonnegative weights and normalized residuals")
        order=np.argsort(z,kind="stable")
        order=order[p[order]>0.]
        if original is None:
            weights,scale=_integers(p[order])
            top,unit=_integers(z[order])
            pairs=((w,w*y) for w,y in zip(weights,top))
        else:
            # Scale all original numbers into the same integer unit before
            # subtracting. There is no rounded numerator or denominator in
            # the theoretical frontier, even for non-dyadic residual ratios.
            y,b,cut=original
            y,b=np.asarray(y,dtype=float),np.asarray(b,dtype=float)
            if (b.shape!=p.shape or y.shape!=p.shape or not np.isfinite(y).all() or
                    not np.isfinite(cut) or np.any(p<=0.) or not np.array_equal(p,cut-b) or
                    not np.array_equal(z,np.clip((y-b)/p,0.,1.))):
                raise ValueError("Inconsistent movement data")
            raw,scale=_integers(np.r_[cut,np.column_stack((b[order],y[order])).ravel()])
            edge=next(raw)
            pairs=((edge-a,max(0,min(edge,y)-a)) for a,y in zip(raw,raw))
            unit=1
        # Each triple is a knot, mass and first moment (the latter in units
        # of 1/unit). Timsort reuses sorted runs of distinct float values.
        atoms=[]
        zero=one=0
        for w,amount in pairs:
            if not amount:
                zero+=w
            elif amount==unit*w:
                one+=w
            else:
                atoms.append((Fraction(amount,unit*w),w,amount))
        atoms.sort(key=lambda row:row[0])
        self._x=[Fraction()]
        masses=[zero]
        amounts=[0]
        for x,w,v in atoms:
            if x==self._x[-1]:
                masses[-1]+=w
                amounts[-1]+=v
            else:
                self._x.append(x)
                masses.append(w)
                amounts.append(v)
        del atoms
        self._x.append(Fraction(1))
        masses.append(one)
        amounts.append(one*unit)
        self.x=np.fromiter(map(float,self._x),dtype=float,count=len(self._x))
        self.W=sum(masses)
        self.scale=Credit(Fraction(self.W,scale))
        self.mass=np.array([w/self.W for w in masses])
        self._left=[]
        self._prefix=[]
        cumulative=value=0
        self._unit=unit
        for w,v in zip(masses[:-1],amounts[:-1]):
            cumulative+=w
            value+=v
            self._left.append(cumulative)
            self._prefix.append(value)
        self.h=np.array([(self.W-u)/self.W for u in self._left])
        self.width=np.diff(self.x)
        self._mean=Fraction(value+amounts[-1],self.W*unit)
        md=self._cross(Fraction(1,2))
        self._base=-self._price(md)
        self.mean,self.median,self.base=Credit(self._mean),float(md),Credit(self._base)
        # Cache scalar solutions only within this instance. No retention across cells.
        self._memo={}

    def _cross(self,h):
        i=bisect_left(self._left,ceil(self.W*(1-h)))
        return self._x[i]

    def _moment(self,t):
        if not 0<=t<=1:
            raise ValueError("Invalid fraction")
        i=bisect_right(self._x,t)-1
        if i==len(self._left):
            return self._mean
        return (Fraction(self._prefix[i],self._unit)+t*(self.W-self._left[i]))/self.W

    def _price(self,t):
        return t-2*self._moment(t)

    def _edges(self,h,best):
        if not 0<=h<=1:
            raise ValueError("Invalid level")
        return ((self._cross((1+h)/2),self._cross(h)) if best else
                (self._cross(h),self._cross(h/2)))

    def _integral(self,h,t,best):
        a,c=self._edges(h,best)
        a,c=min(a,t),min(c,t)
        first,last=self._moment(a),self._moment(c)
        if best:
            return 2*first-a+h*(c-a)+self._moment(t)-last
        return 2*last-first-(c-a)*h

    def _strength(self,t,target,best):
        """Least u with suffix area >= target, using h=u or h=1-u.

        Each interval's survival is a clipped affine function of u.
        All breakpoints occur in two sorted lists from the original CDF.
        Find the bracketing pair with two binary searches, then interpolate.
        """
        def area(u):
            h=u if best else 1-u
            return self._integral(h,Fraction(1),best)-self._integral(h,t,best)
        lo,hi=Fraction(),Fraction(1)
        if area(lo)>=target:
            return lo
        if area(hi)<target:
            return None
        n=len(self._left)
        for coef in (1,2):
            low,high=0,n
            while low<high:
                mid=(low+high)//2
                left=self._left[n-1-mid if best else mid]
                v=Fraction(coef*left,self.W)
                point=1-v if best else v-(coef-1)
                if point<=lo:
                    low=mid+1
                elif point>=hi:
                    high=mid
                elif area(point)<target:
                    lo=point
                    low=mid+1
                else:
                    hi=point
                    high=mid
        y0,y1=area(lo),area(hi)
        u=lo+(target-y0)*(hi-lo)/(y1-y0)
        if area(u)!=target:
            raise ArithmeticError("Area interpolation missed its target")
        return u

    def _saving(self,s):
        if not np.isfinite(s) or s>self.mean+TOL:
            raise ValueError("A saving larger than the oracle is impossible")
        return min(self._mean,max(self._base,_q(s)))

    def level(self,saving,best=False):
        s=self._saving(saving)
        key=(s,best)
        if key not in self._memo:
            u=self._strength(Fraction(),s,best)
            if u is None:
                raise ArithmeticError("Missing level at attainable credit")
            self._memo[key]=u if best else 1-u
        return self._memo[key]

    def survival(self,h,best=False):
        if best:
            return np.maximum(2.*self.h-1.,np.minimum(float(h),self.h))
        return np.minimum(self.h,np.maximum(2.*self.h-float(h),0.))

    def price(self,t):
        return float(self._price(_q(t)))

    def moment(self,t):
        return float(self._moment(_q(t)))

    def cost(self,t,h,best=False):
        t,h=_q(t),_q(h)
        return float(self._price(t)-self._integral(h,Fraction(1),best)+self._integral(h,t,best))

    def converter(self,t,saving):
        if not 0.<=t<=1.:
            raise ValueError("Invalid requested floor")
        if self._saving(saving)<=self._base:
            return Converter(t,0.,max(t,self.median))
        a,c=self._edges(self.level(saving),False)
        if _q(t)<=a:
            return Converter(t,1.,0.)
        if _q(t)>=c:
            return Converter(t,0.,t)
        return Converter(t,float((c-_q(t))/(c-a)),float(c))

    def floor(self,saving,extra=0.,best=False):
        """Maximum feasible floor rounded down. Return None if even zero fails."""
        if not np.isfinite(extra) or extra<0.:
            raise ValueError("Invalid extra saving requirement")
        h=self.level(saving,best)
        slack=self._saving(saving)-_q(extra)
        if slack<0:
            return None
        def risk(i):
            t=self._x[i]
            return self._price(t)+self._integral(h,t,best)-slack
        left,right=0,len(self._x)-1
        if risk(right)<=0:
            return 1.
        while right-left>1:
            mid=(left+right)//2
            if risk(mid)<=0:
                left=mid
            else:
                right=mid
        a,b=self._x[left],self._x[right]
        u,v=risk(left),risk(right)
        return _down(a-u*(b-a)/(v-u))

    def allows(self,saving,t,extra=0.):
        """Compare a target directly, without rounding the frontier down."""
        if not np.isfinite(t) or _q(t)>1:
            return False
        if _q(t)<0 or not np.isfinite(extra) or _q(extra)<0:
            raise ValueError("Invalid target or additional saving")
        target=_q(t)
        h=self.level(saving)
        return self._price(target)+self._integral(h,target,False)+_q(extra)<=self._saving(saving)

    def needed(self,t,extra=0.,best=False):
        """Least credit, including constant-action value, or None if impossible.

        best=True refers to a hypothetical oracle, not a mere lower bound.
        The float values self.mean and self.base denote the two exact endpoints.
        """
        if not np.isfinite(extra) or extra<0. or not 0.<=t<=1.:
            raise ValueError("Invalid floor or extra saving requirement")
        t=_q(t)
        u=self._strength(t,self._price(t)+_q(extra),best)
        if u is None:
            return None
        result=self._integral(u if best else 1-u,Fraction(1),best)
        if result==self._base:
            return self.base
        rounded=float(result)
        if _q(rounded)<result or rounded<=self.base:
            rounded=float(np.nextafter(rounded,np.inf))
        return self.mean if rounded>=self.mean else rounded

    def paired_law(self,h,best=False):
        """Quantile coupling using exact jumps, then cast for LP comparisons."""
        h=_q(h)
        lo,hi=[Fraction()],[Fraction()]
        for q in self._left:
            p=1-Fraction(q,self.W)
            a=(max(2*p-1,min(h,p)) if best else min(p,max(Fraction(),2*p-h)))
            lo.append(1-a)
            hi.append(1-(2*p-a))
        lo.append(Fraction(1))
        hi.append(Fraction(1))
        cuts=sorted(set(lo+hi))
        left,right,mass=[],[],[]
        for a,b in zip(cuts,cuts[1:]):
            left.append(self.x[bisect_right(lo,a)-1])
            right.append(self.x[bisect_right(hi,a)-1])
            mass.append(float(b-a))
        return np.array(left),np.array(right),np.array(mass)
