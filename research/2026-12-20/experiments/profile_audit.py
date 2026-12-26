"""Sequential finite-population check with calibrated importance weights for event sizes.

The sampler knows every event's proposed movement and record count. Label-derived
quantities enter only in reveal(), for the queried event identifiers.
"""
import numpy as np
from scipy.special import logsumexp

from experiments.exposure_policy import support


STEPS=np.array([.125,.25,.5,.75,1.])
STAKES=np.array([.025,.05,.1,.2,.4,.8])
DESIGNS=("universal","rows","events","mixture","row_only")


def leverage(size,mass):
    """Largest probability of each size class for any admissible profile."""
    n,m=np.asarray(size,float),np.asarray(mass,float)
    if (n.ndim!=1 or not n.size or n.shape!=m.shape or np.any(n<=0.) or np.any(m<0.)
            or not np.any(m>0.) or not np.isfinite(n).all() or not np.isfinite(m).all()
            or not (np.diff(n)>0.).all()):
        raise ValueError("Need positive sorted sizes with nonnegative masses")
    before=np.cumsum(m)
    after=np.r_[np.cumsum((m/n)[:0:-1])[::-1],0.]
    return m/(before+n*after)


def sharp_bound(size):
    g=np.diff(.25*np.log(np.asarray(size,float)))
    return 1.+np.tanh(g).sum()


def sharp_masses(size):
    """Extremal movement masses with denominator proportional to sqrt(n)."""
    n=np.sqrt(np.asarray(size,float))
    p=1./(1.+n[1:]/n[:-1])
    return n*(np.r_[1.,1.-p]-np.r_[p,0.])


def design(size,mass,mode):
    if mode not in DESIGNS:
        raise ValueError("Unknown sampling method")
    cap=leverage(size,mass)
    if mode=="universal":
        return cap/cap.sum(),float(cap.sum())
    p=mass/mass.sum()
    if mode=="row_only":
        return p,1.
    e=mass/size
    e/=e.sum()
    q={"rows":p,"events":e,"mixture":.5*(p+e)}[mode]
    seen=q>0.
    return q,float(np.max(cap[seen]/q[seen]))


def minimum_log(size,score,den,kind):
    """Rows of score are numerator vectors. Bound all log wealths from below."""
    a=np.asarray(score,float)
    b=np.broadcast_to(den,a.shape)
    r=a.sum(1)/den.sum()
    for _ in range(128):
        _,w=support(size,r[:,None]*b-a,kind)
        v=(w*a).sum(1)/(w*b).sum(1)
        if np.max(abs(r-v))<=1.e-10*max(1.,np.max(abs(v))):
            low=v-1.e-9*(1.+np.abs(v))
            if (support(size,low[:,None]*b-a,kind)[0]<=0.).all():
                return low
        r=v
    raise ArithmeticError("Could not verify lower log-wealth bound")


def increments(ratio,stakes=STAKES):
    """For a row of normalized signed errors return the log of a betting factor."""
    return np.log1p(-np.asarray(ratio)[...,None]*stakes)


def aggregate(x,index,n):
    out=np.zeros((n,)+x.shape[1:])
    np.add.at(out,index,x)
    return out


class Audit:
    """One cohort, one reference, one deadline. Draw with replacement in a batch."""

    def __init__(self,counts,movement,mode="universal",steps=STEPS,stakes=STAKES):
        c,m=np.asarray(counts),np.asarray(movement,float)
        self.steps,self.stakes=np.array(steps,float),np.array(stakes,float)
        if (m.ndim!=1 or c.shape!=m.shape or not len(m) or (c<1).any() or
                not np.isfinite(c).all() or (c!=c.astype(int)).any() or not np.isfinite(m).all()
                or np.any(m<=0.) or self.stakes.ndim!=1 or not self.stakes.size
                or not ((self.stakes>0)&(self.stakes<1)).all() or self.steps.ndim!=1
                or not self.steps.size or not ((self.steps>0)&(self.steps<=1)).all()
                or not (np.diff(self.steps)>0.).all() or mode not in DESIGNS):
            raise ValueError("Invalid event cohort or audit configuration")
        self.mass=m/m.sum()
        self.size,self.index=np.unique(c,return_inverse=True)
        self.mode=mode
        self.kind="row" if mode=="row_only" else "all"
        self.D=len(self.size)
        self.total=np.bincount(self.index,weights=self.mass,minlength=self.D)
        self.known=np.zeros(len(m),bool)
        self.num=len(self.steps)
        self.known_loss=np.zeros((self.D,self.num))
        self.known_log=np.zeros((self.D,self.num,len(self.stakes)))
        self.history=np.zeros_like(self.known_log)
        self.witness=False
        self.draws=0
        self.pending=None
        self.evidence=np.full(self.num,-np.inf)

    def remaining(self):
        use=np.flatnonzero(~self.known)
        return use,np.bincount(self.index[use],weights=self.mass[use],minlength=self.D)

    def draw(self,n,rng):
        if self.pending is not None or not isinstance(n,(int,np.integer)) or n<=0:
            raise ValueError("Complete the previous draw and specify a positive integer size")
        use,mass=self.remaining()
        if not len(use):
            return np.empty(0,dtype=int)
        q,kappa=design(self.size,mass,self.mode)
        ix=self.index[use]
        p=q[ix]*self.mass[use]/mass[ix]
        if not np.isfinite(p).all() or (p<=0.).any() or not np.isclose(p.sum(),1.,atol=1.e-10):
            raise ArithmeticError("Invalid probability of sampling an event")
        ids,freq=np.unique(rng.choice(len(use),int(n),replace=True,p=p),return_counts=True)
        self.pending=(use[ids],freq,p[ids],max(1.,kappa))
        return use[ids]

    def reveal(self,ids,ratio,high):
        """ratio[e,j] = event absolute-loss change at step j / (step j * movement[e])."""
        z=np.asarray(ratio,float)
        h=np.asarray(high)
        if self.pending is None:
            raise ValueError("No draw requested")
        ix,freq,p,kappa=self.pending
        if (not np.array_equal(ids,ix) or z.shape!=(len(ix),self.num) or h.shape!=ix.shape
                or not np.isin(h,[0,1]).all() or not np.isfinite(z).all() or (abs(z)>1.+1.e-9).any()
                or (np.diff(z,axis=1)<-1.e-9).any() or (abs(z[h.astype(bool)]+1.)>1.e-8).any()):
            raise ValueError("Return ordered bounded scores only for the requested event IDs")
        z=np.maximum.accumulate(np.clip(z,-1.,1.),axis=1)
        mult=int(freq.sum())
        log= increments(z,self.stakes)*self.mass[ix,None,None]
        batch=aggregate(log*(freq/p)[:,None,None],self.index[ix],self.D)
        self.history+=(mult*self.known_log+batch)/kappa
        self.known_log+=aggregate(log,self.index[ix],self.D)
        self.known_loss+=aggregate(z*self.mass[ix,None],self.index[ix],self.D)
        self.known[ix]=True
        self.witness|=bool(h.any())
        self.draws+=mult
        self.pending=None
        # Lower-bound a mixture valid for every fixed profile having adverse sign.
        terms=self.history.reshape(self.D,-1).T
        lower=minimum_log(self.size,terms,self.total,self.kind).reshape(self.num,-1)
        logwealth=logsumexp(lower,axis=1)-np.log(len(self.stakes))
        self.evidence=np.maximum(self.evidence,logwealth)

    def deterministic(self):
        # All unqueried normalized errors could be +1.
        _,mass=self.remaining()
        worst,_=support(self.size,self.known_loss.T+mass,self.kind)
        return worst< -1.e-12

    def select(self,alpha):
        if not 0.<alpha<1.:
            raise ValueError("Miscoverage must be between zero and one")
        if not self.witness:
            return 0.
        eligible=self.deterministic()|(self.evidence>=-np.log(alpha))
        return float(self.steps[eligible].max(initial=0.))
