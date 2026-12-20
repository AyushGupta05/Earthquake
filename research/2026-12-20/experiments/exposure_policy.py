"""Minimax retention of high-outcome savings under uncertain event multiplicity."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog


CDF = np.array([.30,.38,.42,.45,.47,.50])
RISK = np.array([1.e-5,1.e-4,1.e-3,1.e-2,.05,.2])
GROUPS = (len(CDF)+1)*(len(RISK)+1)


def features(at_reference,score):
    c,s=np.broadcast_arrays(at_reference,score)
    if c.ndim!=1 or not np.isfinite(c).all() or not np.isfinite(s).all():
        raise ValueError("Need vectors of finite probabilities")
    if (c< -1.e-9).any() or (c>1.+1.e-9).any() or (s<0.).any() or (s>1.).any():
        raise ValueError("Invalid probability")
    bucket=np.searchsorted(RISK,s,side="right")
    return np.searchsorted(CDF,c,side="right")+(len(CDF)+1)*bucket,bucket


def support(size,totals,kind="all"):
    """Maximize sum_j totals_j w_j. Constraint w_1=1, w_j >= w_{j+1} >= w_j n_j/n_{j+1}.

    Each leading index is a separate optimization, all on the same increasing sizes.
    Return the value and a maximizing profile for each vector.
    """
    n=np.asarray(size,dtype=float)
    b=np.asarray(totals,dtype=float)
    if (n.ndim!=1 or not n.size or n[0]<=0. or not (np.diff(n)>0.).all() or
            b.ndim<1 or b.shape[-1]!=len(n) or not np.isfinite(n).all() or
            not np.isfinite(b).all()):
        raise ValueError("Need ordered positive sizes and finite aligned totals")
    w=np.ones_like(b)
    val=b.sum(axis=-1)
    if kind=="row":
        return val,w
    if kind=="endpoints":
        inv=n[0]/n
        alt=(b*inv).sum(axis=-1)
        return np.maximum(alt,val),np.where((alt>val)[...,None],inv,w)
    if kind!="all":
        raise ValueError("Unknown exposure class")
    v=b[...,-1].copy()
    for j in range(len(n)-2,-1,-1):
        w[...,j+1]=np.where(v>0.,1.,n[j]/n[j+1])
        v=b[...,j]+v*w[...,j+1]
    return v,np.cumprod(w,axis=-1)


def worst_mean(size,totals,mass,kind="all"):
    """Exact up to numerical precision by support-function root finding.

    Every numerator contribution at size j must have a corresponding denominator.
    """
    n,a,b=map(lambda x:np.asarray(x,float),(size,totals,mass))
    if (a.shape!=n.shape or b.shape!=n.shape or not np.isfinite(b).all() or
            (b<0.).any() or b.sum()<=0. or (a[b==0.]!=0.).any()):
        raise ValueError("Inconsistent denominator")
    ratio=a.sum()/b.sum()
    for _ in range(100):
        _,w=support(n,a-ratio*b,kind)
        update=np.sum(a*w)/np.sum(b*w)
        if abs(update-ratio)<=1.e-13*max(1.,abs(update)):
            return float(update),w
        ratio=update
    raise ArithmeticError("Did not converge to weighted maximum")


def minimum_ratio(size,actual,den,kind="all"):
    """Compute all adverse retention ratios together using the same recurrence."""
    if (actual.shape!=den.shape or actual.ndim!=2 or den.shape[1]!=len(size)
            or not len(actual) or not np.isfinite(den).all() or (den<0.).any()
            or (den.sum(1)<=0.).any() or (actual[den==0.]!=0.).any()):
        raise ValueError("Inconsistent denominators for weighted retention")
    r=actual.sum(1)/den.sum(1)
    for _ in range(100):
        _,w=support(size,r[:,None]*den-actual,kind)
        v=(actual*w).sum(1)/(den*w).sum(1)
        if abs(r-v).max()<=1.e-13:
            return float(v.min())
        r=v
    raise ArithmeticError("Nonconvergent retention ratios")


@dataclass(frozen=True)
class Plan:
    gate: np.ndarray
    retention: float
    mean_retention: float
    objective: float
    rounds: int
    constraints: int
    # Maximum weighted mean excess (with margin), per unit of proposed movement.
    residual: float
    # Upper bound from last outer approximation, allowing LP tolerances.
    upper: float

    def predict(self,r,move,groups):
        if (r.shape!=move.shape or r.shape!=groups.shape or (move<0.).any()
                or not np.isfinite(r).all() or not np.isfinite(move).all()
                or (groups<0).any() or (groups>=len(self.gate)).any()):
            raise ValueError("Invalid forecast input")
        return r+move*self.gate[groups]


class Problem:
    """A finite calibration set. No evaluation features or labels required."""

    def __init__(self,r,move,y,size,group,bucket,t,weight=None,groups=GROUPS):
        r,move,y,size,group,bucket=map(np.asarray,(r,move,y,size,group,bucket))
        w=np.ones_like(r,dtype=float) if weight is None else np.asarray(weight,float)
        if (r.ndim!=1 or not len(r) or any(v.shape!=r.shape or not np.isfinite(v).all()
                for v in (r,move,y,size,group,bucket,w)) or (move<0.).any() or
                (w<=0).any() or (size<=0).any() or not np.isfinite(t)
                or (group<0).any() or (group>=groups).any() or (group!=group.astype(int)).any()
                or ((move>0.)&(r+move>t+1.e-9)).any()):
            raise ValueError("Invalid calibration panel")
        self.groups=groups
        active=move>0.
        self.uses=np.unique(group[active].astype(int))
        self.size,self.index=np.unique(size[active],return_inverse=True)
        self.group=group[active].astype(int)
        self.mass=move[active]*w[active]
        self.z=np.clip((y[active]-r[active])/move[active],0.,1.)
        if not len(self.mass):
            return
        self.mass/=self.mass.sum()
        # Prefixes of descending risk, and of actual severity starting at t.
        g=bucket[active]
        high=y[active]
        subset=[g>=k for k in np.unique(g)]
        subset.extend(high>=v for v in np.unique(high[high>=t]))
        masks=np.array(subset,dtype=bool)
        self.masks=masks
        self.den=np.stack([np.bincount(self.index[m],weights=self.mass[m],
                          minlength=len(self.size)) for m in masks])
        self.den_sum=self.den.sum(axis=1)
        self.den/=self.den_sum[:,None]
        self.aggregate=np.bincount(self.group,weights=self.mass,minlength=groups)

    def loss(self,x,margin):
        u=x[self.group]
        return self.mass*((1.+margin)*u-2.*np.minimum(u,self.z))

    def tot(self,a):
        return np.bincount(self.index,weights=a,minlength=len(self.size))

    def cost_cut(self,x,profile,margin):
        # Supporting hyperplane of the convex absolute-error change at x.
        u=x[self.group]
        v=self.mass*profile[self.index]
        v/=v.sum()
        right=u>=self.z
        coef=np.bincount(self.group,weights=v*(np.where(right,1.,-1.)+margin),
                         minlength=self.groups)
        bound=2.*np.sum(v[right]*self.z[right])
        return np.r_[coef,0.],float(bound)

    def gains(self,x):
        u=self.mass*x[self.group]
        return np.stack([self.tot(np.where(m,u,0.)) for m in self.masks])/self.den_sum[:,None]

    def gain_cut(self,k,profile):
        v=self.mass*profile[self.index]*self.masks[k]
        coef=np.bincount(self.group,weights=v/v.sum(),minlength=self.groups)
        return np.r_[-coef,1.],0.

    def solve(self,kind="all",common=False,margin=.02,tol=2.e-8):
        if not np.isfinite(margin) or not 0.<=margin<=1. or not 0.<tol<.1:
            raise ValueError("Invalid loss margin or tolerance")
        if not len(self.mass):
            return Plan(np.zeros(self.groups),1.,1.,1.,0,0,0.,1.)
        if common:
            # Only observed cells can receive the common multiplier.
            def excess(v):
                return support(self.size,self.tot(self.loss(np.full(self.groups,v),margin)),kind)[0]
            lo,hi=0.,1.
            if excess(hi)<=0.:
                lo=hi
            else:
                for _ in range(55):
                    mid=(lo+hi)/2
                    if excess(mid)<=0.:
                        lo=mid
                    else:
                        hi=mid
            x=np.zeros(self.groups)
            x[self.uses]=lo
            residual=worst_mean(self.size,self.tot(self.loss(x,margin)),self.tot(self.mass),kind)[0]
            return Plan(x,lo,lo,lo,0,0,residual,hi)
        upper=np.zeros(self.groups+1)
        upper[self.uses]=1.
        upper[-1]=1.
        objective=np.r_[.05*self.aggregate,.95]
        a,b=[],[]

        def add(pair):
            row,rhs=pair
            a.append(row)
            b.append(rhs)

        # Valid cuts through the origin avoid infeasible initial directions.
        add(self.cost_cut(np.zeros(self.groups),np.ones_like(self.size),margin))
        if kind!="row":
            add(self.cost_cut(np.zeros(self.groups),self.size[0]/self.size,margin))
        for iteration in range(1,801):
            res=linprog(-objective,A_ub=np.array(a),b_ub=np.array(b),bounds=np.c_[0.*upper,upper],
                        method="highs",options={"primal_feasibility_tolerance":1.e-10,
                        "dual_feasibility_tolerance":1.e-10})
            if not res.success:
                raise ArithmeticError(res.message)
            x=np.clip(res.x[:-1],0.,upper[:-1])
            alpha=float(np.clip(res.x[-1],0.,1.))
            initial=len(a)
            cost=self.tot(self.loss(x,margin))
            base=self.tot(self.mass)
            val,profile=support(self.size,cost-tol*base,kind)
            if val>0.:
                add(self.cost_cut(x,profile,margin))
            earned=self.gains(x)
            gap,adversary=support(self.size,(alpha-tol)*self.den-earned,kind)
            for k in np.flatnonzero(gap>0.):
                add(self.gain_cut(k,adversary[k]))
            if len(a)==initial:
                residual=worst_mean(self.size,cost,base,kind)[0]
                lower=minimum_ratio(self.size,earned,self.den,kind)
                retained=float(np.sum(self.aggregate*x))
                target=.95*lower+.05*retained
                if residual>tol+1.e-9 or lower<alpha-tol-1.e-9 or target> -res.fun+4*tol:
                    raise ArithmeticError("Final verification failed")
                return Plan(x,lower,retained,target,iteration,len(a),residual,-float(res.fun))
        raise ArithmeticError("Did not converge to weighted feasible plan")
