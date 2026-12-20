"""P49. A fractional vote constructed from absolute-loss differences."""
import numpy as np


NAMES = ("P49","P49_single","P49_equal","P49_cost3","P49_separate","P49_reverse",
         "P49_event","P49_pool","P49_label","P49_site","P49_tail","P49_raw",
         "P49_eq","P49_keep","P49_add")


def movement(y,w,p,e,t):
    """Sum useful and available lengths within each deadline on the high stratum."""
    y,w,p,e = (np.asarray(z,float) for z in (y,w,p,e))
    if (p.ndim!=2 or p.shape!=e.shape or not p.size or y.shape!=(len(p),) or
        w.shape!=y.shape or not np.isfinite(t) or np.any(w<=0.) or
        not all(np.isfinite(v).all() for v in (y,w,p,e))):
        raise ValueError("Expected finite paired forecasts and positive weights")
    length = abs(e-p)
    reached = .5*(length+abs(p-y[:,None])-abs(e-y[:,None]))
    if reached.min()<-1.e-11 or (reached-length).max()>1.e-11:
        raise ArithmeticError("Triangle bound violated")
    def total(a):
        return np.einsum("ij,i->j",a,w*(y>=t))
    return total(reached.clip(0.,length)),total(length)


def share(good,total,draws=2,cost=2.):
    if not isinstance(draws,int) or draws not in (1,2) or not np.isfinite(cost) or cost<=0.:
        raise ValueError("Invalid agreement rule")
    a,b = np.asarray(good,float),np.asarray(total,float)
    if (a.shape!=b.shape or not np.isfinite([a,b]).all() or np.any(a<0.)
        or np.any(b<a)):
        raise ValueError("Useful length outside total")
    h = np.divide(a,b,out=np.zeros_like(a),where=b>0.)
    return h**draws/(h**draws+cost*(1.-h)**draws)


def learn(y,w,n,p,e,t):
    n = np.asarray(n,float)
    if n.shape!=np.shape(y) or np.any(n<1.) or not np.isfinite(n).all():
        raise ValueError("Need a full event count per recording")
    a,b = movement(y,w,p,e,t)
    c,d = movement(y,w/n,p,e,t)
    total,good = b.sum(),a.sum()
    return dict(common=share(good,total),single=share(good,total,1),
                equal=share(good,total,cost=1.),cost3=share(good,total,cost=3.),
                separate=share(a,b),reverse=share(total-good,total),
                event=share(c.sum(),d.sum()),useful=good,length=total)


def decide(weights,p,e,u,v,site,label,sensor,tail,raw):
    """At interface time use the current column only, with precomputed weights."""
    p,e,u,v,site,label,sensor,tail,raw = map(lambda z:np.asarray(z,float),
                                           (p,e,u,v,site,label,sensor,tail,raw))
    if p.ndim!=1 or not p.size or any(z.shape!=p.shape or not np.isfinite(z).all()
                             for z in (p,e,u,v,site,label,sensor,tail,raw)):
        raise ValueError("Unaligned forecasts")
    def move(a,b,key="common"):
        g = np.asarray(weights[key],float)
        if g.shape not in ((),a.shape) or not np.isfinite(g).all() or np.any((g<0.)|(g>1.)):
            raise ValueError("Expected a per-deadline vote")
        return a+g*(b-a)
    out = {"P49":move(u,v)}
    for key in ("single","equal","cost3","separate","reverse","event"):
        out["P49_"+key] = move(u,v,key)
    peer_and_rounding = u-(p+.25*(sensor-p))
    out.update(P49_pool=move(p,v),P49_label=move(label,v),P49_site=move(site,v),
               P49_tail=move(u,tail),P49_raw=move(u,raw),P49_eq=move(u,e),
               P49_keep=move(u,v+peer_and_rounding),P49_add=u+(move(p,v)-p))
    return out
