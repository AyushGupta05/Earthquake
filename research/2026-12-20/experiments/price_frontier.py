"""P24. Certified approximation of every price, followed by one ordered menu."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize,linprog

from experiments.price_core import bracket


def target(price):
    return .0002*(1.-price)+.01*price


def support_path(cost):
    """Active columns and their closed price intervals for (1-s)M+sH."""
    cost = np.asarray(cost,float)
    if cost.ndim!=2 or cost.shape[0]!=2 or not cost.size or not np.isfinite(cost).all():
        raise ValueError("Expected two finite risk coordinates for each action")
    m,h = cost
    path = []
    for j in np.lexsort((h,m)):
        if path and (m[j]==m[path[-1]] or h[j]>=h[path[-1]]):
            continue
        while len(path)>=2:
            a,b = path[-2:]
            if (m[b]-m[a])*(h[b]-h[j])<(m[j]-m[b])*(h[a]-h[b]):
                break
            path.pop()
        path.append(j)
    active = np.array(path)
    dm,dh = np.diff(m[active]),-np.diff(h[active])
    edge = np.r_[0.,dm/(dm+dh),1.]
    if (np.diff(edge)< -1.e-12).any():
        raise ArithmeticError("Nonmonotone price intervals")
    return active,np.maximum.accumulate(edge)


def score_at(cost,prices):
    m,h = np.asarray(cost)
    s = np.asarray(prices)
    return (1.-s[:,None])*m+s[:,None]*h


def simplex(x):
    v = np.maximum(0.,np.asarray(x,float))
    if not np.isfinite(v).all() or v.sum()<=0.:
        raise ValueError("Invalid simplex vector")
    return v/v.sum()


def game(regret):
    """Rows are policies, columns are adversary choices. Return primal and dual."""
    a = np.asarray(regret,float)
    if a.ndim!=2 or not a.size or not np.isfinite(a).all():
        raise ValueError("Empty or nonfinite game")
    # Shift large common values away before solving sub-magnitude-unit games.
    origin = float(a.mean())
    scale = max(1.e-8,float(np.max(np.abs(a-origin))))
    d = (a-origin)/scale
    m,n = d.shape
    lp = linprog(np.r_[np.zeros(m),1.],A_ub=np.column_stack((d.T,-np.ones(n))),
         b_ub=np.zeros(n),A_eq=np.r_[np.ones(m),0.][None,:],b_eq=[1.],
         bounds=[(0.,None)]*m+[(None,None)],method="highs",
         options={"primal_feasibility_tolerance":1.e-9,"dual_feasibility_tolerance":1.e-9})
    if not lp.success:
        raise ArithmeticError(lp.message)
    p = simplex(lp.x[:-1])
    q = simplex(-lp.ineqlin.marginals)
    upper = float(np.max(np.sum(a*p[:,None],axis=0)))
    lower = float(np.min(np.sum(a*q,axis=1)))
    if not -1.e-10<=upper-lower<=max(1.e-9,scale*2.e-7):
        raise ArithmeticError("Inconsistent primal and dual")
    return p,q,lower,upper


def solve_price(design,x,price,initial,maxiter=48):
    """Any of these gradients provides a valid lower bound, even on early stop."""
    v = np.array([1.-price,price])
    delta = target(price)*.35
    supports = []
    best = [np.inf,None]
    def evaluate(alpha):
        point = design.support(x,alpha,delta)
        supports.append(point.lower())
        if (alpha>=0.).all() and abs(alpha.sum()-1.)<1.e-7:
            val = float(np.sum(v*point.actual))
            if val<best[0]:
                best[:] = val,alpha.copy()
        return float(np.sum(v*point.smooth)),np.sum(v[:,None]*point.gradient,axis=0)
    result = minimize(evaluate,initial,jac=True,method="SLSQP",bounds=[(0.,1.)]*len(initial),
              constraints={"type":"eq","fun":lambda a:float(a.sum())-1.,
                           "jac":lambda a:np.ones(len(a))},
              options={"ftol":1.e-10,"maxiter":maxiter})
    evaluate(simplex(result.x))
    cost = design.support(x,simplex(best[1]),delta)
    supports.append(cost.lower())
    def cut_game():
        arr = np.asarray(supports)
        # The dual over cuts gives a certified lower bound. Compute it
        # directly from the returned probabilities, not a solver flag.
        matrix = (1.-price)*arr[:,0]+price*arr[:,1]
        _,dual,bound,_ = game(matrix.T)
        lower = np.sum(dual[:,None,None]*arr,axis=0)
        return bound,lower
    bound,cut = cut_game()
    if bound>np.sum(v*cost.actual)+1.e-8:
        raise ArithmeticError("Lower bound exceeds a feasible value")
    return cost.alpha,cost.actual,cut,result.success,len(supports)


@dataclass
class Envelope:
    weights: np.ndarray
    edge: np.ndarray
    risk: np.ndarray
    bounds: np.ndarray
    queries: int
    calls: int
    limited: int

    def values(self,x):
        if self.weights.shape[1]!=x.shape[1]:
            raise ValueError("Expert count changed")
        return np.einsum("nk,dk->nd",x,self.weights,optimize=False)

    def price_error(self):
        return np.maximum(0.,np.min(score_at(self.risk,self.edge),axis=1)-self.bounds)


def enrich(design,x,budget=40,maxiter=48):
    x = np.ascontiguousarray(x,dtype=float)
    if budget<1 or maxiter<1:
        raise ValueError("Need positive numerical budgets")
    weights = np.eye(x.shape[1])
    risk = design.costs(x)
    cuts = []
    queries = []
    calls = failed = 0
    while True:
        active,prices = support_path(risk)
        value = score_at(risk[:,active],prices).min(1)
        if cuts:
            c = np.asarray(cuts)
            lower = ((1.-prices[:,None,None])*c[None,:,0,:]
                     +prices[:,None,None]*c[None,:,1,:]).min(2).max(1)
            if np.any(lower>value+1.e-8):
                raise ArithmeticError("Global supporting cut contradicts feasible cost")
            gap = (value-lower)/target(prices)
            if len(queries)>=budget or gap.max()<=1.:
                break
            distance = np.abs(np.asarray(queries)[None,:]-prices[:,None]).min(1)
            gap[distance<1.e-11] = -np.inf
            if gap.max()<=1.:
                break
            j = int(np.argmax(gap))
        else:
            j = 0
        s = float(prices[j])
        start = weights[active[min(j,len(active)-1)]]
        if 0<j<len(active):
            start = .5*(start+weights[active[j-1]])
        opt,cost,cut,success,work = solve_price(design,x,s,start,maxiter)
        queries.append(s)
        calls += work
        failed += int(not success)
        cuts.append(cut)
        # Keep genuine improvements. An affine lower bound is still usable
        # if the numerical search found no significantly better policy.
        if value[j]-np.sum(cost*np.array([1.-s,s]))>.05*target(s):
            weights = np.vstack((weights,opt))
            risk = np.column_stack((risk,cost))
    # At little additional cost the lower certificate can mix supporting
    # hyperplanes from *different* queries as well. The actual dual
    # objective remains a valid bound even with a finite solver tolerance.
    for j in np.flatnonzero(value-lower>.25*target(prices)):
        s = prices[j]
        matrix = (1.-s)*c[:,0,:]+s*c[:,1,:]
        bound = game(matrix.T)[2]
        lower[j] = max(lower[j],bound)
    if np.any(lower>value+1.e-8):
        raise ArithmeticError("Certified bound exceeds a feasible action")
    return Envelope(weights[active],prices,risk[:,active],lower,len(queries),calls,failed)


def endpoints(delta,prices):
    """Excess for both ends of each column's interval in row-major order."""
    s = np.column_stack((prices[:-1],prices[1:]))
    if delta.shape!=(2,len(s)):
        raise ValueError("Inconsistent policy and interval count")
    return (1.-s)*delta[0,:,None]+s*delta[1,:,None]


@dataclass
class ProjectionMix:
    terms: list

    def predict(self,x,t):
        if not self.terms:
            raise ValueError("No projection terms")
        z = np.zeros_like(x,dtype=float)
        for w,lo,hi in self.terms:
            z += w*bracket(x,t,lo,hi)
        if np.any(np.diff(z,axis=1)<-1.e-9):
            raise ArithmeticError("Unordered menu")
        return z


def project_menu(design,x,envelope,limit=80,tolerance=1.e-7):
    """Endpoint adversary. Every dual request is answered by two weighted PAVAs."""
    prices = envelope.edge
    query = np.column_stack((prices[:-1],prices[1:]))
    if (query.shape!=(x.shape[1],2) or limit<1 or tolerance<0.
            or not np.isfinite(tolerance) or not np.allclose(
                   design.costs(x),envelope.risk,rtol=1.e-9,atol=1.e-9)):
        raise ValueError("Menu and risk envelope differ")
    dual = np.full(query.shape,1./query.size)
    candidates,costs = [],[]
    for _ in range(limit):
        p = dual+1.e-9/dual.size
        lo = np.sum((1.-query)*p,axis=1)
        hi = lo+np.sum(query*p,axis=1)/design.prior
        # Redundant upper endpoints at floating precision can have zero
        # low cost. The perturbation is checked against the measured gap.
        lo = np.maximum(lo,1.e-25)
        ratio = np.maximum.accumulate(hi/lo)
        hi = ratio*lo
        z = bracket(x,design.t,lo,hi)
        d = endpoints(design.costs(z)-envelope.risk,prices)
        if np.sum(p*d)>1.e-8:
            raise ArithmeticError("Dual projection incurred positive aggregate regret")
        candidates.append((lo,hi))
        costs.append(d.ravel())
        if len(costs)==1:
            first = ProjectionMix([(1.,lo,hi)])
        mixing,q,_,upper = game(costs)
        if upper<=tolerance:
            break
        dual = q.reshape(query.shape)
    projected = ProjectionMix([(w,*v) for w,v in zip(mixing,candidates) if w>0.])
    u = projected.predict(x,design.t)
    actual = float(endpoints(design.costs(u)-envelope.risk,prices).max())
    if actual>upper+1.e-8:
        raise ArithmeticError("Barycenter exceeds separated loss bound")
    return projected,first,dict(rounds=len(costs),terms=len(projected.terms),
                    linear_excess=upper,actual_excess=actual,converged=upper<=tolerance)
