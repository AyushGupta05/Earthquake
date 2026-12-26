"""P148. Protect a paired risk estimate against invalid cross-products.

Rows describe recipients, columns describe possible donors. A matrix is needed
only by the tiny exact solver and tests. The gain path takes linear storage.
"""
from itertools import permutations

import numpy as np


def threshold(n,variance,proxy,max_centered):
    """Certified upper bound on the conditional minimax soft threshold.

    variance is the exact conditional permutation variance of the sample mean.
    proxy bounds its sub-Gaussian parameter using row or column ranges.
    max_centered bounds the largest entry after subtracting main effects.
    """
    v,s,a = np.broadcast_arrays(*[np.asarray(x,float) for x in (variance,proxy,max_centered)])
    if n<2 or np.any(v<0.) or np.any(s<0.) or np.any(a<0.) or not np.isfinite([v,s,a]).all():
        raise ValueError("Expected finite nonnegative inputs and at least two pairs")
    if np.any(v>s*(1.+1.e-8)):
        raise ValueError("Inconsistent variance and range bounds")
    x = np.log(2.*n*(n-1.)**2)
    full = np.sqrt(2.*s*x)
    # Surplus second moment by integration of the sub-Gaussian tail.
    ratio = np.divide(v,s,out=np.ones_like(s),where=(v>0.)&(s>0.))
    integral = np.sqrt(2.*s*(np.log(4.*n)-np.log(ratio)))
    # Carlen, Lieb and Loss on the doubly centered matrix.
    bernstein = np.sqrt(4.*v*(n-1.)/n*x)+(2.*a/(3.*n))*x
    return np.minimum.reduce([full,integral,bernstein,(n-1.)*np.sqrt(v)])


def soft(observed,product,t):
    diff = observed-product
    return product+np.sign(diff)*np.maximum(abs(diff)-t,0.)


def matrix_stats(matrix):
    g = np.asarray(matrix,float)
    k = len(g)
    if k<2 or g.shape!=(k,k) or not np.isfinite(g).all():
        raise ValueError("Expected a finite square matrix of order at least two")
    a,b = np.trace(g)/k,g.mean()
    # Subtract arbitrary row and column offsets first. Constant margins
    # should give exactly zero variance even with a large common offset.
    z = (g-g[:,[0]])-(g[[0],:]-g[0,0])
    h = z-z.mean(1,keepdims=True)-z.mean(0,keepdims=True)+z.mean()
    v = np.square(h).mean()/(k-1.)
    proxy = min(np.square(np.ptp(g,axis=i)).mean() for i in (0,1))/(2.*k)
    return a,b,v,proxy,np.max(abs(h))


def exact_radius(values,prob,k):
    """Least uniform perturbation for a discrete permutation distribution."""
    z,p = np.asarray(values,float),np.asarray(prob,float)
    if (k<2 or z.ndim!=1 or z.size==0 or p.shape!=z.shape or not np.isfinite([p,z]).all()
            or (p<0.).any() or abs(p.sum()-1.)>1.e-10):
        raise ValueError("Invalid orbit")
    p = p/p.sum()
    x = abs(z-np.sum(p*z))
    budget = np.sum(p*np.square(x))/k
    low,high = 0.,np.max(x)
    for _ in range(64):
        m = .5*(low+high)
        if np.sum(p*np.square(np.maximum(x-m,0.)))>budget:
            low = m
        else:
            high = m
    return float(high)


def orbit(matrix):
    a,b,v,s,m = matrix_stats(matrix)
    n = len(matrix)
    if n>8:
        raise ValueError("Direct enumeration is limited to order eight")
    perms = np.asarray(list(permutations(range(n))))
    y = np.asarray(matrix)[np.arange(n),perms].mean(1)
    t = exact_radius(y,np.full(len(y),1./len(y)),n)
    return y,t,threshold(n,v,s,m)


def _prefix(z):
    return np.r_[0.,np.cumsum(z)]


def contrast(y,p,d,r,q,level=-np.inf,weight=None):
    """Paired and product absolute-error gains with a valid analytic radius.

    Each row is one independent unit for the idealized theory. A record's
    target indicator is applied in normalized-residual space to every donor,
    including its own. Weights multiply recipient gains, never donor masses.
    """
    y,p,d,r,q = [np.asarray(z,float) for z in (y,p,d,r,q)]
    n = y.size
    w = np.ones(n) if weight is None else np.asarray(weight,float)
    if (n<2 or any(z.shape!=(n,) for z in (y,p,d,r,q,w)) or (d<=0.).any()
            or (w<0.).any() or not np.isfinite([y,p,d,r,q,w]).all()
            or not (np.isfinite(level) or level==-np.inf)):
        raise ValueError("Expected aligned finite inputs and positive scale")
    u = (y-p)/d
    cut = (level-p)/d
    z = np.sort(u)
    obs = np.mean(w*(abs(r-y)-abs(q-y))*(u>=cut))
    # At most three intervals per row. Difference arrays accumulate the
    # slopes and intercepts of all active pieces into each donor column.
    lo,hi = (np.minimum(r,q)-p)/d,(np.maximum(r,q)-p)/d
    start = np.searchsorted(z,cut)
    left = np.maximum(start,np.searchsorted(z,lo))
    right = np.maximum(start,np.searchsorted(z,hi))
    end = np.full(n,n)
    width = (q-r)*w
    sign = np.sign(q-r)*w
    ps,ps2 = _prefix(z),_prefix(z*z)
    row = np.zeros(n)
    rowsq = np.zeros(n)
    slope,intercept = np.zeros(n+1),np.zeros(n+1)
    zero = np.zeros(n)
    def segment(a,b,m,c):
        count = b-a
        first,second = ps[b]-ps[a],ps2[b]-ps2[a]
        row[:] += m*first+c*count
        rowsq[:] += m*m*second+2.*m*c*first+c*c*count
        for delta,value in ((slope,m),(intercept,c)):
            delta[:] += np.bincount(a,weights=value,minlength=n+1)
            delta[:] -= np.bincount(b,weights=value,minlength=n+1)
    segment(start,left,zero,-width)
    segment(left,right,2.*d*sign,(2.*p-r-q)*sign)
    segment(right,end,zero,width)
    col = np.cumsum(slope[:-1])*z+np.cumsum(intercept[:-1])
    b = row.mean()/n
    if not np.isclose(b,col.mean()/n,rtol=1.e-9,atol=1.e-10):
        raise ArithmeticError("Column sums disagree")
    h2 = rowsq.sum()-(np.sum(row*row)+np.sum(col*col))/n+n*n*b*b
    var = max(0.,h2)/(n*n*(n-1.))
    # A monotone contrast on the accepted suffix, preceded by zeros.
    def gain(x):
        return w*(abs(r-x)-abs(q-x))
    first = gain(p+d*z[start.clip(max=n-1)])
    last = gain(p+d*z[-1])
    rr = np.where(start==0,abs(last-first),np.maximum.reduce(
        [abs(first),abs(last),abs(last-first)]))
    rr[start==n] = 0.
    # Bound each column's oscillation by twice the largest possible movement.
    delta = np.zeros(n+1)
    np.maximum.at(delta,start,abs(width))
    cr = 2.*np.maximum.accumulate(delta[:-1])
    proxy = min(np.sum(rr*rr),np.sum(cr*cr))/(2.*n*n)
    bound = 2.*min(np.max(rr),np.max(cr))
    # Cancellation can dominate the centered norm on constant/additive
    # matrices. Fall back to the range bound in that numerical regime.
    if h2<=1.e-10*max(rowsq.sum(),1.e-30) or var>proxy:
        t = np.sqrt(2.*proxy*np.log(2.*n*(n-1.)**2))
    else:
        t = float(threshold(n,var,proxy,bound))
    return dict(observed=obs,product=b,variance=var,proxy=proxy,bound=bound,
                radius=t,soft=soft(obs,b,t),hard=obs if abs(obs-b)>t else b)
