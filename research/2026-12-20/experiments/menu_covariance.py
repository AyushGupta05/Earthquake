"""P150. Simultaneous gain comparisons under an uncertain pairing law.

The inputs to the spectral rule are two lists, one independent unit per
entry, and a fixed vector kernel. See docs/menu-covariance.md for the
assumptions of the product-law and adaptation bounds.
"""
from dataclasses import dataclass
import numpy as np

from experiments.block_guard import GroupEvidence, local_stats, parts

BETA = .75
ETA = 1./(8.*np.sqrt(2.))
TOL = 1.e-10
METHODS = ("P150", "linear", "separate", "centered", "observed", "product",
           "half", "block", "block_one")


def sym(m):
    return .5*(m+m.T)


def product(x,y):
    # A matrix product on the last axis. Use explicit sums for small
    # matrices and a contiguous dot for large blocks. Check every output.
    if x.size<=4096 and y.ndim==2:
        z = np.einsum("...i,ij->...j",x,y,optimize=False)
    else:
        z = np.dot(x,y)
    if not np.isfinite(z).all():
        raise ArithmeticError("Non-finite matrix product")
    return z


def outer_rows(x):
    return product(x.T,x)


@dataclass
class Margins:
    n: int
    observed: np.ndarray
    product: np.ndarray
    k: np.ndarray
    w: np.ndarray


def dense(values):
    """Reference computation. values[i,j] is the vector for recipient i and donor j."""
    g = np.asarray(values, float)
    if (g.ndim != 3 or g.shape[0] != g.shape[1] or g.shape[0]<2
            or not g.shape[2] or not np.isfinite(g).all()):
        raise ValueError("Expected finite n by n by p gains")
    n,_,p = g.shape
    a = np.trace(g,axis1=0,axis2=1)/n
    b = g.mean((0,1))
    row, col = g.mean(1)-b, g.mean(0)-b
    h = (g-g[:,[0]])-(g[[0]]-g[0,0])
    h = h-h.mean(0)-h.mean(1,keepdims=True)+h.mean((0,1))
    k = outer_rows(h.reshape(-1,p))/(n*n*(n-1))
    w = (outer_rows(row)+outer_rows(col))/(2.*n*(n-1))
    return Margins(n,a,b,k,w)


@dataclass
class Filter:
    basis: np.ndarray
    cap: np.ndarray
    correction: np.ndarray
    negative: float
    excess: float


def spectral(k,w,beta=BETA):
    """Normalized maximum-trace common covariance, then symmetric transport.

    Compute square roots on numerical supports. The polar factor avoids
    applying two inverse square roots to the same small singular value.
    """
    k, w = np.asarray(k, float), np.asarray(w, float)
    if (k.ndim!=2 or k.shape!=w.shape or k.shape[0]!=k.shape[1] or not len(k)
            or not np.isfinite([k,w]).all() or not np.isfinite(beta) or beta<0.):
        raise ValueError("Invalid covariance inputs")
    k, w = sym(k), beta**2*sym(w)
    scale = max(float(abs(k).max()), float(abs(w).max()))
    if scale==0.:
        return Filter(k[:,:0],k,k,0.,0.)
    k, w = k/scale, w/scale
    eig, u = np.linalg.eigh(k)
    values, v = np.linalg.eigh(w)
    negative = max(0.,-eig[0],-values[0])
    if negative>1.e-6:
        raise ArithmeticError(f"Indefinite covariance matrix ({negative:g})")
    good = eig > 1.e-12*max(1.,eig[-1])
    root = np.sqrt(eig[good])
    u = u[:,good]
    zero = np.zeros_like(k)
    good = values > 1.e-12*max(1.,values[-1])
    if not len(root) or not good.any():
        return Filter(u,zero,zero,negative,0.)
    # Only remove directions before the joint diagonalization. Truncating
    # K+W on the eigenvalue scale independently can remove cross terms of
    # order sqrt(tolerance), large enough to break the W bound.
    block = np.column_stack((u*root,v[:,good]*np.sqrt(values[good])))
    r,d,h = np.linalg.svd(block,full_matrices=False)
    keep = d > TOL*d[0]
    d,r = d[keep],r[:,keep]
    left = h[keep,:len(root)]
    a,v = np.linalg.eigh(sym(product(left,left.T)))
    m = np.minimum(a,1.-a)
    active = m>TOL
    if not active.any():
        return Filter(u,zero,zero,negative,0.)
    factor = product(r*d,v[:,active]*np.sqrt(m[active]))
    cap = product(factor,factor.T)
    coords = product(u.T,factor)
    left, _, right = np.linalg.svd(root[:,None]*coords, full_matrices=False)
    local = sym(product(product(coords,right.T),left.T)/root)
    lam, base = np.linalg.eigh(local)
    z = product(u,base)
    c = sym(product(z*lam.clip(0.,1.),z.T))
    actual = sym(product(product(c,k),c))
    gap = max(0.,np.linalg.eigvalsh(actual-w)[-1],np.linalg.eigvalsh(actual-k)[-1],
              float(abs(cap-actual).max()))
    if gap>1.e-6:
        raise ArithmeticError(f"Transport comparison lost precision ({gap:g})")
    return Filter(u,scale*cap,c,float(negative),float(gap))


def partition(n,p,read,basis,permutation,chunk=32768):
    """Local permutation evidence for the true and the companion assignment.

    read receives equal numbers of recipient and donor blocks and returns
    every cross-comparison within each block. No complete matrix is needed.
    """
    r = basis.shape[1]
    size = p+2*r
    total = np.zeros(size)
    variance = np.zeros(size)
    maximum = np.zeros(size)
    average = np.zeros(p)
    start = 0
    for b,count in parts(n):
        rows = np.arange(start,start+count*b).reshape(count,b)
        step = max(1,chunk//(b*b))
        for i in range(0,len(rows),step):
            ix = rows[i:i+step]
            real = read(ix,ix)
            if r:
                other = read(ix,permutation[ix])
                average += np.trace(other,axis1=1,axis2=2).sum(0)/n
                real = np.concatenate((real,product(real,basis),product(other,basis)),axis=-1)
            v,z,m = local_stats(real.transpose(0,3,1,2),n)
            total += v.sum(0)
            variance += z.sum(0)
            maximum = np.maximum(maximum,m.max(0))
        start += count*b
    return average,total,variance,maximum


def combine(margins,read,permutation,beta=BETA,eta=ETA):
    """Estimate one vector of contrasts. Caller supplies a fresh uniform permutation."""
    n, a, b = margins.n, margins.observed, margins.product
    k,w = margins.k,margins.w
    p = len(a)
    perm = np.asarray(permutation)
    if (n<2 or not p or np.shape(a)!=(p,) or np.shape(b)!=(p,)
            or np.shape(k)!=(p,p) or not np.isfinite([a,b]).all()
            or not 0.<eta<=1. or perm.dtype.kind not in "iu"
            or not np.array_equal(np.sort(perm),np.arange(n))):
        raise ValueError("Need aligned gains, a valid budget and a permutation")
    op = spectral(k,w,beta)
    u, c = op.basis,op.correction
    r = u.shape[1]
    a2,local,var,bound = partition(n,p,read,u,perm)
    raw = GroupEvidence(n,a,b,local[:p],var[:p],bound[:p])
    paired,j1,_,_ = raw.choose()
    loose,j2,_,_ = raw.choose(1.)
    y = np.zeros(p)
    rejected = companion = 0
    if r:
        paired2 = product(np.stack((a,a2)),u)
        extra = [t[p:].reshape(2,r) for t in (local,var,bound)]
        problem = GroupEvidence(n,paired2,product(b,u),*extra)
        _,mask,_,_ = problem.choose(eta/np.sqrt(p))
        values = (paired2-product(b,u))*mask
        y = product(u,values[0]-values[1])
        rejected,companion = map(int,mask.sum(axis=1))
    delta = np.sqrt(2./n)*eta
    s = (1.-delta)/(1.+delta)
    diag = np.divide(np.maximum(np.diag(w),0.),np.diag(k),out=np.zeros(p),where=np.diag(k)>0.)
    separate = np.minimum(beta*np.sqrt(diag),1.)
    result = dict(P150=b+y+s*product(c,a-b-y), linear=b+product(c,a-b),
                  separate=b+separate*(a-b), centered=b+y, observed=a,
                  product=b, half=(a+b)*.5, block=paired, block_one=loose)
    if not np.isfinite(list(result.values())).all():
        raise ArithmeticError("Non-finite estimate")
    summary = dict(rank=r,dimension=p,negative=op.negative,excess=op.excess,
                   rejects=rejected,companion=companion,raw=j1.sum(),loose=j2.sum(),
                   trace_k=np.trace(k),trace_w=np.trace(w),trace_q=np.trace(op.cap),
                   trace_c=np.trace(c),move=np.linalg.norm(result["P150"]-b),
                   gap=np.linalg.norm(a-b))
    return result,summary


def estimate(values,permutation,beta=BETA,eta=ETA):
    g = np.asarray(values,float)
    return combine(dense(g),lambda i,j:g[i[:,:,None],j[:,None,:]],permutation,beta,eta)
