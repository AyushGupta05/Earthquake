"""P66. Station identifiability from within-earthquake contrasts using only training rows."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse import csr_matrix


def variance(x,precision):
    """Diagonal of precision times the posterior covariance and its diagonal bound.

    x has one row per represented event and no empty columns. The call needs
    a dense matrix of order min(events, sites), even if the panel is sparse.
    """
    if (x.ndim!=2 or not min(x.shape) or not np.isfinite(precision) or precision<=0.
            or np.any(x.data<0.) or not np.isfinite(x.data).all()):
        raise ValueError("Expected a positive precision and a finite incidence matrix")
    x = csr_matrix(x,dtype=float)
    x.sum_duplicates()
    m,d = np.asarray(x.sum(1)).ravel(),np.asarray(x.sum(0)).ravel()
    if not np.isfinite(m).all() or min(m.min(),d.min())<=0.:
        raise ValueError("Only occupied events and sites are allowed")
    z = x.multiply((1./np.sqrt(m))[:,None]).tocsr()
    diagonal = (d-np.asarray(z.multiply(z).sum(0)).ravel()).clip(0.)
    direct = precision/(precision+diagonal)
    if len(d)<=len(m):
        l = np.diag(d+precision)-(z.T@z).toarray()
        v = solve_triangular(cholesky(l,lower=True),np.eye(len(d)),lower=True)
        est = precision*np.einsum("ij,ij->j",v,v)
    else:
        q = 1./(d+precision)
        a = z.multiply(q).tocsr()
        inv = cholesky(np.eye(len(m))-(a@z.T).toarray(),lower=True)
        diag = np.empty(len(d))
        for offset in range(0,len(d),512):
            sl = slice(offset,offset+512)
            b = solve_triangular(inv,a[:,sl].toarray(),lower=True)
            diag[sl] = np.einsum("ij,ij->j",b,b)
        est = precision*(q+diag)
    if not np.isfinite(est).all() or (est>1.+1.e-8).any() or (direct>est+1.e-8).any():
        raise ArithmeticError("Posterior variance bounds failed")
    return est.clip(0.,1.),direct


@dataclass
class Support:
    c: float
    direct: float
    local: dict

    def at(self,sites):
        return np.array([self.local.get(k,0.) for k in sites])


def fit(event,site,high,w,precision=1.):
    event,site,high = map(np.asarray,(event,site,high))
    w = np.asarray(w,float)
    if (w.ndim!=1 or not w.size or any(x.shape!=w.shape for x in (event,site,high))
            or high.dtype.kind!="b" or not np.isfinite(w.sum()) or (w<=0.).any()
            or not np.isfinite(precision) or precision<=0.):
        raise ValueError("Need aligned events, stations, mask and positive weights")
    if not high.any():
        return Support(0.,0.,{})
    w = w/w.mean()
    _,e = np.unique(event[high],return_inverse=True)
    sites,j = np.unique(site,return_inverse=True)
    represented,s = np.unique(j[high],return_inverse=True)
    x = csr_matrix((w[high],(e,s)))
    keep,approx = variance(x,precision)
    mass = np.bincount(j,weights=w)[represented]/w.sum()
    c = np.dot(mass,1.-keep)
    d = np.dot(mass,1.-approx)
    return Support(float(np.clip(c,0.,1.)),float(np.clip(d,0.,1.)),
                   dict(zip(sites[represented],1.-keep)))


def policy(u,v,g,offset,sites,support,reference,cutoff,controls=True):
    from experiments.compact import preserve
    u,v,a,r = (np.asarray(x,float) for x in (u,v,offset,reference))
    if (u.ndim!=1 or not u.size or not 0.<=g<=1. or not np.isfinite(cutoff)
            or any(k.shape!=u.shape for k in (v,a,r)) or len(sites)!=len(u)
            or not np.isfinite([u,v,a,r]).all()):
        raise ValueError("Misaligned compact forecast")
    link = support[1.]
    def use(c,move=None,share=None):
        if not np.isfinite(c).all() or (np.asarray(c)<0).any() or (np.asarray(c)>1).any():
            raise ValueError("Invalid station connectivity")
        return u+(np.maximum(g,c*c) if share is None else share)*(v-u)+(c if move is None else move)*a
    c = link.c
    q = use(c)
    out = {"P66":q}
    if controls:
        out.update(P66_direct=use(link.direct),P66_local=use(link.at(sites)),
                P66_union=use(c,share=g+(1.-g)*c*c),P66_single=use(c,share=max(g,c)),
                P66_light=use(support[.5].c),P66_heavy=use(support[2.].c),
                P66_full=use(c,move=1.),P66_site=use(c,share=g),P66_weight=use(c,move=0.),
                P66_alarm=preserve(q,r,[cutoff]))
    return out
