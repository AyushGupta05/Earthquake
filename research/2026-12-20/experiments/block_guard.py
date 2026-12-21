"""P149. Return to the observed pairing when the local permutation test rejects."""
from dataclasses import dataclass

import numpy as np

from experiments.pairing_guard import contrast


def parts(n,target=None):
    if n<2 or int(n)!=n or (target is not None and (target<2 or int(target)!=target)):
        raise ValueError("At least two pairs per block")
    width = max(2,int(np.ceil(np.log(n)))) if target is None else int(target)
    k = max(1,n//width)
    b,extra = divmod(n,k)
    return tuple((size,count) for size,count in ((b+1,extra),(b,k-extra)) if count)


def penalty(n):
    return 1./max(1.,np.log(n))


def exponent(n,eta,offset,variance,maximum):
    """Smallest x >= 1 sufficing for the integrated conditional Bernstein bound."""
    c,v,m = np.broadcast_arrays(*(np.asarray(z,float) for z in (offset,variance,maximum)))
    if (n<2 or not np.isfinite([c,v,m]).all() or (v<0.).any() or (m<0.).any()
            or not 0.<eta<=1.):
        raise ValueError("Check sample size, moments and budget")
    scale = np.hypot(c,np.sqrt(v))
    denom = np.where(scale>0.,scale,1.)
    a,b,d = np.abs(c)/denom,np.sqrt(2.*v)/denom,(m/3.)/denom
    # The decreasing upper bound controls the energy of the *global*
    # pairing contrast, whose local permutation average need not vanish.
    def fits(x):
        u = a+b*np.sqrt(x+1.)+d*np.hypot(x+1.,1.)
        return 2.*np.exp(-x)*u**2 <= eta**2/n
    lo = np.ones_like(c)
    hi = np.full_like(c,8.*np.log(4.*n/eta))
    for _ in range(20):
        valid = fits(hi)
        if valid.all():
            break
        hi = np.where(valid,hi,2.*hi)
    else:
        raise ArithmeticError("Could not bracket the threshold")
    for _ in range(45):
        x = (lo+hi)*.5
        accepted = fits(x)
        lo = np.where(accepted,lo,x)
        hi = np.where(accepted,x,hi)
    return np.where(fits(np.ones_like(hi)),1.,hi)


@dataclass
class GroupEvidence:
    n: int
    observed: object
    product: object
    local_product: object
    variance: object
    maximum: object

    def choose(self,eta=None):
        v,m = self.variance,self.maximum
        eta = penalty(self.n) if eta is None else eta
        x = exponent(self.n,eta,self.local_product-self.product,v,m)
        radius = np.sqrt(2.*v*x)+m*x/3.
        diff = self.observed-self.local_product
        reject = (v>0.)&(np.abs(diff)>radius)
        return np.where(reject,self.observed,self.product),reject,radius,x


def local_stats(g,n):
    """One or many disjoint b × b blocks with the same size b. Includes 1/n."""
    a = np.asarray(g,float)
    b = a.shape[-1]
    if a.ndim<2 or a.shape[-2]!=b or b<2 or n<b or not np.isfinite(a).all():
        raise ValueError("Check block dimensions")
    value = a.sum((-2,-1))/(b*n)
    # Pre-center to avoid a spurious variance under constant margins.
    z = a-a[...,:,:1]-(a[...,:1,:]-a[...,:1,:1])
    h = z-z.mean(axis=-2,keepdims=True)-z.mean(axis=-1,keepdims=True)
    h += z.mean(axis=(-2,-1),keepdims=True)
    var = np.sum(h*h,axis=(-2,-1))/((b-1)*n*n)
    bound = np.minimum((b-1)*np.sqrt(var),2.*b*np.max(abs(a),axis=(-2,-1))/n)
    return value,var,bound


def assemble(n,a,b,sizes,read):
    start = 0
    local,v,m = 0.,0.,0.
    for width,count in sizes:
        end = start+width*count
        rows = np.arange(start,end).reshape(count,width)
        g = read(rows)
        value,var,bound = local_stats(g,n)
        local += np.sum(value)
        v += np.sum(var)
        m = max(m,np.max(bound))
        start = end
    if start!=n:
        raise ValueError("Incomplete partition")
    return GroupEvidence(n,a,b,local,v,m)


def evidence(matrix,target=None):
    g = np.asarray(matrix,float)
    n = len(g)
    if g.shape!=(n,n) or not np.isfinite(g).all():
        raise ValueError("Expected a finite square matrix")
    return assemble(n,np.trace(g)/n,np.mean(g),parts(n,target),
                    lambda ix:g[ix[:,:,None],ix[:,None,:]])


def gains(y,p,d,r,q,level=-np.inf,weight=None,target=None):
    """Use a sorted global integral and only O(n log n) local entries by default."""
    y,p,d,r,q = [np.asarray(t,float) for t in (y,p,d,r,q)]
    n = len(y)
    w = np.ones(n) if weight is None else np.asarray(weight,float)
    totals = contrast(y,p,d,r,q,level,w)
    u,cut = (y-p)/d,(level-p)/d
    sizes = parts(n,target)
    if sizes==((n,1),):
        # For the single-block benchmark the sorted contrast already
        # supplies the whole second moment. The extremum on the accepted
        # suffix is attained at its first or last donor.
        z = np.sort(u)
        j = np.searchsorted(z,cut)
        first,last = p+d*z[j.clip(max=n-1)],p+d*z[-1]
        def absolute(x):
            return w*abs(abs(x-r)-abs(x-q))*(j<n)
        maximum = max(np.max(absolute(first)),np.max(absolute(last)))
        v = totals["variance"]
        bound = min((n-1)*np.sqrt(v),2.*maximum)
        return GroupEvidence(n,totals["observed"],totals["product"],totals["product"],v,bound)
    def read(ix):
        donor = u[ix][:,None,:]
        loc = ix[:,:,None]
        value = p[loc]+d[loc]*donor
        return w[loc]*(abs(value-r[loc])-abs(value-q[loc]))*(donor>=cut[loc])
    return assemble(n,totals["observed"],totals["product"],sizes,read)
