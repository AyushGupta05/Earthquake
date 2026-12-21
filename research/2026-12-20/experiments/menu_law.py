"""One-law feasibility for medians under positive upper-step prices.

Two equivalent linear programs and batched reuse by weak order.
"""
import numpy as np
from scipy.optimize import linprog


EPS = 1.e-7
KINDS = ("exact","tiny","point01","envelope")


def inputs(lo,hi,price):
    lo,hi,price = np.asarray(lo,float),np.asarray(hi,float),np.asarray(price,float)
    if (lo.ndim!=1 or hi.shape!=lo.shape or not len(lo) or price.shape!=(len(lo),2)
            or not np.isfinite([lo,hi]).all() or np.any(lo>hi)
            or not np.isfinite(price).all() or not (price[:,1]>=1.).all()):
        raise ValueError("Invalid intervals or upper-step queries")
    return lo,hi,price


def solve(A,b,equality=False):
    m = A.shape[1]
    c = np.zeros(m)
    c[-1] = -1.
    kw = {"A_eq":np.r_[np.ones(m-1),0.][None],"b_eq":[1.]} if equality else {}
    ans = linprog(c,A_ub=A,b_ub=b,bounds=[(0.,1.)]*(m-1)+[(None,None)],method="highs",
                  options={"primal_feasibility_tolerance":1.e-9,
                           "dual_feasibility_tolerance":1.e-9},**kw)
    if not ans.success:
        raise ArithmeticError(ans.message)
    if np.max(np.sum(A*ans.x,axis=1)-b)>EPS:
        raise ArithmeticError("Margin infeasible at returned solution")
    return float(-ans.fun)


def direct(lo,hi,price):
    """Independent atom and open-cell program. Ranks of knots have even parity."""
    lo,hi,price = inputs(lo,hi,price)
    knots = np.unique(np.r_[lo,hi,price[:,0]])
    cells = np.arange(-1,2*len(knots))
    rows = []
    for x,y,(s,a) in zip(lo,hi,price):
        i,j,k = 2*knots.searchsorted([x,y,s])
        w = np.where(cells<k,1.,a)
        rows.append(np.r_[w*((cells<i)-.5),1.])
        rows.append(np.r_[w*((cells>j)-.5),1.])
    return solve(np.array(rows),np.zeros(len(rows)),True)


def reduced(lo,hi,price):
    """Eliminate every CDF ordinate except the mass below each distinct cutoff."""
    lo,hi,price = inputs(lo,hi,price)
    s,a = price.T
    cuts,inv = np.unique(s,return_inverse=True)
    n,m = len(a),len(cuts)
    k = np.unique(np.r_[lo,hi,s])
    z = np.eye(m+1)[:m]
    def inequalities(value,left):
        # Expression for the bound on the CDF before lo or through hi.
        low = (value<=s) if left else (value<s)
        unit = np.where(low,1.,a)
        c = np.where(low,.5*a,.5)
        coef = z[inv]*np.where(low,-.5*(a-1.),.5*(a-1.)/a)[:,None]
        coef[:,-1] = (-1. if left else 1.)/unit
        at = 2*k.searchsorted(value)+int(not left)
        extra = -1 if not left else 2*len(k)
        index = np.r_[at,2*k.searchsorted(cuts),extra]
        constant = np.r_[c,np.zeros(m),float(left)]
        return index,np.vstack([coef,z,np.zeros((1,m+1))]),constant
    lower,B,v = inequalities(hi,False)
    upper,D,w = inequalities(lo,True)
    i,j = np.nonzero(lower[:,None]<=upper[None,:])
    # Include all preceding lower bounds, including the bound at a tied node.
    use = (i!=j)|(i<n)
    i,j = i[use],j[use]
    return solve(B[i]-D[j],w[j]-v[i])


def ranks(matrix):
    """Encode comparisons including exact ties among actions and price cutoffs."""
    x = np.asarray(matrix,float)
    if x.ndim!=2 or not (0<x.shape[1]<=255) or not np.isfinite(x).all():
        raise ValueError("Need up to 255 finite coordinates per row")
    order = x.argsort(axis=1,kind="stable")
    y = np.take_along_axis(x,order,axis=1)
    first = np.c_[np.ones(len(y),bool),y[:,1:]!=y[:,:-1]]
    code = np.empty_like(first,np.uint8)
    np.put_along_axis(code,order,np.cumsum(first,axis=1).astype(np.uint8),axis=1)
    return code


class Cache:
    """One price system per cache. Classify signs only outside the tolerance band."""
    def __init__(self,prices):
        self.price = np.array(prices,float,copy=True)
        if self.price.ndim!=2:
            raise ValueError("Need a price matrix")
        n = len(self.price)
        inputs(np.zeros(n),np.zeros(n),self.price)
        if 3*n>255:
            raise ValueError("Too many queries for compact ranks")
        self.margin = {}
        self.checks = {}

    def batch(self,lo,hi,kind):
        n = len(self.price)
        if (kind not in KINDS or lo.ndim!=2 or lo.shape!=hi.shape or lo.shape[1]!=n
                or np.any(lo>hi) or not len(lo)):
            raise ValueError("Invalid menu batch")
        s = np.broadcast_to(self.price[:,0],lo.shape)
        code = np.ascontiguousarray(ranks(np.c_[lo,hi,s]))
        keys = code.view(np.dtype((np.void,3*n))).ravel()
        unique,ids,back = np.unique(keys,return_index=True,return_inverse=True)
        result = np.empty(len(unique))
        for i,(key,j) in enumerate(zip(unique,ids)):
            token = key.tobytes()
            if token not in self.margin:
                self.margin[token] = reduced(lo[j],hi[j],self.price)
            m = self.margin[token]
            status = -1 if m< -EPS else int(m>EPS)
            if (kind,status) not in self.checks:
                other = direct(lo[j],hi[j],self.price)
                if abs(other-m)>EPS:
                    raise ArithmeticError("CDF and atom problems disagree")
                self.checks[kind,status] = (m,other,token.hex())
            result[i] = m
        return result[back.reshape(-1)]

    def audit(self,low,high):
        low,high = np.asarray(low,float),np.asarray(high,float)
        if low.shape!=high.shape or np.any(low>high):
            raise ValueError("Invalid extremal range")
        out = {kind:[] for kind in KINDS}
        for pos in range(0,len(low),16384):
            l,h = low[pos:pos+16384],high[pos:pos+16384]
            for name,tol in zip(KINDS,(0.,EPS,.01,EPS)):
                a,b = l-tol,(h if name=="envelope" else l)+tol
                out[name].append(self.batch(a,b,name))
        out = {k:np.concatenate(v) for k,v in out.items()}
        for a,b in (("exact","tiny"),("tiny","point01"),("tiny","envelope")):
            if np.any(out[b]<out[a]-EPS):
                raise ArithmeticError("Relaxation tightened the score")
        return out
