"""P79. Select a scalar price from disagreement by sequence, then fit the two graphs."""
import numpy as np

from experiments.proximal import Potential,train,pairs,solve,vectors


def norm_group(length,inv):
    value = np.bincount(inv,weights=length)
    return float(np.sqrt(np.sum(np.square(value))))


def premium(a,b,y,w,groups,t):
    a,b = pairs(a,b)
    y,w,_ = vectors(y,w,a)
    if (not len(w) or np.shape(groups)!=a.shape or np.any(w<=0.) or
            not np.isfinite(t) or not np.isfinite(w.sum())):
        raise ValueError("Invalid design sample")
    inv = np.unique(groups,return_inverse=True)[1]
    d = abs(b-a)
    base = w*d
    high = y>=t
    scale = norm_group(base,inv)
    mass = float(base[high].sum())
    eta = scale/mass if mass>0. else 0.
    price = w*(1.+eta*high)
    exposure = price*d
    noise = norm_group(exposure,inv)
    beta = min(.5,noise/exposure.sum()) if noise>0. else 0.
    if not np.isfinite([scale,mass,eta,price.sum(),beta]).all():
        raise ArithmeticError("Invalid price")
    return price,float(beta),dict(scale=scale,mass=mass,eta=eta,beta=float(beta),
                   exposure=float(exposure.sum()),noise=noise,
                   up_norm=norm_group(exposure*(a<b),inv),down_norm=norm_group(exposure*(a>b),inv))


def constant(a,b,y,w,fraction,beta):
    """Weighted median of the clipped progress fractions, with a prior atom."""
    move = b-a
    mass = abs(move)*w
    total = mass.sum()
    if total==0.:
        return float(fraction)
    t = np.divide(y-a,move,out=np.zeros_like(a),where=move!=0.)
    values = np.r_[t.clip(0.,1.),fraction]
    ix = np.argsort(values)
    h = np.cumsum(np.r_[mass,beta*total][ix])
    return float(values[ix[np.searchsorted(h,.5*h[-1])]])


def cuts(a,b,y,w,prior,beta):
    def one(part):
        return solve(np.minimum(a,b)[part],np.maximum(a,b)[part],y[part],w[part],
                     np.array([0.,1.]),prior[part],beta)
    return Potential(one(a<b),one(b<a))


def loss(x,y,w,prior,beta):
    return float(np.sum(w*(abs(x-y)+beta*abs(x-prior)))/w.sum())


def experiment(a,b,e,y,w,seq,t,full,prior,test):
    """The three test columns are restricted to one deadline. There are no test labels."""
    a,b = pairs(a,b)
    y,w,e,_ = vectors(y,w,e,a)
    u,v,s = vectors(*test)
    if not 0.<=prior<=full<=1.:
        raise ValueError("Unordered progress")
    price,beta,stats = premium(a,b,y,w,seq,t)
    base = a+prior*(b-a)
    default = u+prior*(v-u)
    main = train(a,b,y,price,prior,beta)
    lo,hi = main.extremes(u,v)
    result = dict(P79=lo+.5*(hi-lo),least=lo,greatest=hi)
    result["damped"] = default+.5*(result["P79"]-default)
    const = constant(a,b,y,price,prior,beta)
    result["constant"] = u+const*(v-u)
    reduced = cuts(a,b,y,price,base,beta)
    result["one_cut"] = reduced.predict(u,v)
    high = y>=t
    equal = w*(1.+high*w.sum()/w[high].sum()) if high.any() else w
    for name,weight,reg in (("no_penalty",price,0.),("no_premium",w,beta),
                            ("relative",equal,beta),("third",price,1./3.)):
        result[name] = train(a,b,y,weight,prior,reg).predict(u,v)
    end = a+full*(b-a)
    for name,p,q,r,first,second in (
            ("expert",base,e,0.,default,s),
            ("short",a,end,prior/full if full else 0.,u,u+full*(v-u))):
        weight,reg,_ = premium(p,q,y,w,seq,t)
        result[name] = train(p,q,y,weight,r,reg).predict(first,second)
    left,right = main.extremes(a,b)
    def risk(x):
        return loss(x,y,price,base,beta)
    fitted = risk(left)
    midpoint = risk(left+.5*(right-left))
    budget = risk(base)
    cut_risk = risk(reduced.predict(a,b))
    if abs(risk(right)-fitted)>2.e-9 or max(midpoint,fitted)>budget+2.e-9 or fitted>cut_risk+2.e-9:
        raise ArithmeticError("Design comparison failed")
    stats.update(prior=prior,full=full,constant=const,prior_loss=budget,extreme_loss=fitted,
                 midpoint_loss=midpoint,constant_loss=risk(a+const*(b-a)),cut_loss=cut_risk,
                 unique_rows=int(np.sum(abs(left-right)<=1.e-9)),rows=len(a))
    return result,main,stats
