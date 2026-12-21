"""P150. Exact margins for an entire thresholded absolute-error menu."""
from dataclasses import dataclass
import numpy as np

from experiments.menu_covariance import Margins, combine, dense, outer_rows, sym


@dataclass
class Kernel:
    """A row holds recipient data. Any residual may be assigned to that row."""
    location: np.ndarray
    scale: np.ndarray
    actions: np.ndarray
    weight: np.ndarray
    residual: np.ndarray
    cutoff: np.ndarray

    @classmethod
    def create(cls,y,location,scale,actions,weight,threshold=-np.inf):
        y,p,d,q,w = [np.asarray(v,float) for v in (y,location,scale,actions,weight)]
        n = y.size
        if (n<2 or any(v.shape!=(n,) for v in (y,p,d,w))
                or q.ndim!=2 or q.shape[0]!=n or q.shape[1]<2
                or not np.isfinite([y,p,d,w]).all() or not np.isfinite(q).all()
                or np.isnan(threshold) or (d<=0.).any() or (w<0.).any()):
            raise ValueError("Expected finite aligned forecasts with positive scales")
        return cls(p,d,q,w,(y-p)/d,(threshold-p)/d)

    def read(self,ix,jx):
        """Within each block read its requested rows against its donor columns."""
        u = self.residual[jx][:,None,:]
        a = ix[:,:,None]
        z = self.location[a]+self.scale[a]*u
        loss = np.abs(z[...,None]-self.actions[ix][:,:,None,:])
        w = self.weight[a]*(u>=self.cutoff[a])
        return (loss[...,:1]-loss[...,1:])*w[...,None]

    def matrix(self):
        ix = np.arange(len(self.weight))[None,:]
        return self.read(ix,ix)[0]

    def observed(self):
        y = self.location+self.scale*self.residual
        loss = np.abs(y[:,None]-self.actions)
        return ((loss[:,[0]]-loss[:,1:])*
                (self.weight*(self.residual>=self.cutoff))[:,None]).mean(0)

    def margins(self):
        """Integrate each contrast and every pairwise squared difference.

        Costs O(n p² + n p log n) time and O(n p + p²) working storage
        for p actions apart from a fixed-size integration chunk.
        """
        p,d,q,w = self.location,self.scale,self.actions,self.weight
        n,num = q.shape
        u = np.sort(self.residual)
        starts = np.searchsorted(u,self.cutoff)
        if starts.min()==n:
            zero = np.zeros(num-1)
            empty = np.zeros((num-1,num-1))
            return Margins(n,zero,zero,empty,empty)
        t = (q-p[:,None])/d[:,None]
        first = np.maximum(np.searchsorted(u,t),starts[:,None])
        m1,m2 = (np.r_[0.,np.cumsum(v)] for v in (u,u**2))
        left = np.minimum(first[:,[0]],first[:,1:])
        right = np.maximum(first[:,[0]],first[:,1:])
        diff = w[:,None]*(q[:,1:]-q[:,[0]])
        slope = (2.*d*w)[:,None]*np.sign(diff)
        intercept = -slope*(t[:,[0]]+t[:,1:])*.5
        row = (diff*((n-right)-(left-starts[:,None]))+
               slope*(m1[right]-m1[left])+intercept*(right-left))/n
        cols = np.arange(num-1)

        def add(at,x):
            idx = at*(num-1)+cols
            out = np.bincount(idx.ravel(),weights=x.ravel(),minlength=(n+1)*(num-1))
            return out.reshape(n+1,num-1)[:-1]

        slopes = add(left,slope)-add(right,slope)
        offsets = add(starts[:,None],-diff)+add(left,intercept+diff)+add(right,diff-intercept)
        col = (slopes.cumsum(0)*u[:,None]+offsets.cumsum(0))/n
        b = row.mean(0)
        if not np.allclose(b,col.mean(0),rtol=1.e-9,atol=1.e-10):
            raise ArithmeticError("Donor and recipient totals disagree")
        row -= b
        col -= b
        main = (outer_rows(row)+outer_rows(col))/n
        sq = distances(q,t,first,n-starts,d,w,m1,m2)
        second = .5*(sq[1:,[0]]+sq[[0],1:]-sq[1:,1:])
        h = sym(second-np.outer(b,b)-main)
        # Near additive tables the true pairing variance is zero. Remove
        # roundoff only relative to the uncentered terms being subtracted.
        mass = max(abs(second).max(),(b*b).max(),abs(main).max())
        if abs(h).max()<=1.e-11*mass:
            h.fill(0.)
        return Margins(n,self.observed(),b,h/(n-1.),main/(2.*(n-1.)))

    def solve(self,permutation,small=48):
        n = len(self.weight)
        observed = dense(self.matrix()) if n<=small else self.margins()
        return combine(observed,self.read,permutation)


def distances(q,t,first,count,d,w,m1,m2):
    """Average squared contrast of all pairs of actions over all n² assignments.

    Between a and b the squared contrast is reduced by 4*(y-a)*(b-y)
    from its constant value (b-a)^2. Every action's suffix index already
    includes the minimum high-label condition.
    """
    n,num = q.shape
    a,b = np.triu_indices(num,1)
    total = np.zeros(len(a))
    step = max(1,65536//len(a))
    for start in range(0,n,step):
        ix = slice(start,start+step)
        x,z = t[ix,a],t[ix,b]
        i,j = first[ix,a],first[ix,b]
        inner = (x+z)*(m1[j]-m1[i])-(m2[j]-m2[i])-x*z*(j-i)
        inner = np.maximum(np.sign(z-x)*inner,0.)
        cap = count[ix,None]*np.square(q[ix,b]-q[ix,a])
        val = np.maximum(0.,cap-4.*np.square(d[ix,None])*inner)
        total += np.sum(np.square(w[ix,None])*val,axis=0)
    matrix = np.zeros((num,num))
    matrix[a,b] = total/(n*n)
    return matrix+matrix.T
