"""P156. Check shared labels by enumeration, and a sparse signed alternative by recursion.

No earthquake data or fitted parameters are used. Risk is the average of all
ordered squared contrasts for the joint example and plain MSE for signs.
"""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom
from threadpoolctl import threadpool_limits

from experiments.edge_oracle import estimate, grid
from experiments.predictable import plugin


def stations(r=(.8, .4), shift=0., model=None):
    """Two noisy local views of a shared sign, with five forecast policies.

    Probabilities allow a biased sign prior and independent errors at each
    station given the sign. The supplied prior can be made wrong.
    """
    if model is None:
        model = shift
    levels = np.asarray(r, float)
    if (levels.shape != (2,) or not np.all(np.abs(levels) <= 1.)
            or not abs(shift) < 1. or not abs(model) < 1.):
        raise ValueError("Invalid correlations or mean sign")
    order = np.array(list(product((-1.,1.), repeat=3)))
    y = order[:,0]
    z = order[:,1:]*y[:,None]
    prob = (1.+shift*y)*np.prod(1.+levels*order[:,1:], axis=1)/8.
    # E(Y | local sign) for each forecast law, computed without the other view.
    mu = (model+levels*z)/(1.+model*levels*z)
    d = np.array([[0.,0.],[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]])
    g = y[:,None]*d.mean(1)
    h = mu@d.T*.5
    np.testing.assert_allclose(prob.sum(),1.)
    if shift == model:
        np.testing.assert_allclose(prob@g,prob@h,atol=1.e-14)
    return prob,g,h


def oracle(prob, g, h):
    """Risk times n for each population comparator under mean agreement."""
    m = g.shape[1]
    i,j = np.triu_indices(m,1)
    a = (g[:,j]-g[:,i])/np.sqrt(m)
    b = (h[:,j]-h[:,i])/np.sqrt(m)
    x = a-b
    np.testing.assert_allclose(prob@x,0.,atol=1.e-14)
    q,c = prob@(x*x),prob@(a*x)
    t = np.clip(np.divide(c,q,out=np.ones_like(c),where=q>0.),0.,1.)
    u = np.clip(c.sum()/q.sum(),0.,1.) if q.sum() else 1.
    B = (np.eye(m)[j]-np.eye(m)[i])/np.sqrt(m)
    target = prob@a

    def risk(value, project=False):
        err = value-target
        if project:
            err = err@B
        return 2.*(prob@np.sum(err**2,axis=1))/m

    return dict(best_pair=risk(a-t*x), projected=risk(a-t*x,True),
                best_scalar=risk(a-u*x), actual=risk(a), auxiliary=risk(b),
                smallest=t.min(), largest=t.max(), scalar=u)


def example(r, shift, model, n, reps=None, seed=156):
    """Enumerate all paths if reps is None. Otherwise draw one order per path."""
    prob,g,h = stations(r,shift,model)
    mu = prob@g
    null = shift == model
    m = g.shape[1]
    if reps is None:
        if n>4:
            raise ValueError("Exact enumeration limited to four groups")
        codes = np.array(list(product(range(len(prob)),repeat=n)))
        mass = prob[codes].prod(axis=1)
    else:
        rng = np.random.default_rng(seed)
        codes = rng.choice(len(prob),size=(reps,n),p=prob)
        mass = np.full(reps,1./reps)
    np.testing.assert_allclose(mass.sum(),1.)
    # The five actions and their differences lie in [-1,1] and [-2,2].
    # Use the same fixed bound 2 on each contrast as in the implementation.
    cap2 = 4.*(m-1)/2.
    i,j = np.triu_indices(m,1)
    moment = lambda x: prob@((x[:,j]-x[:,i])**2).sum(1)/m
    q = n*moment(g-h)/cap2
    u = .5*n*moment(g)/cap2+.125*q
    comp = oracle(prob,g,h) if null else {}
    allowance = 2./m*cap2/n**2*(27.+4.*np.log1p(q)+4.*np.log1p(u))
    order = np.arange(n)[None,:]
    values = {}
    skipped, discord, gap = [], [], []
    for row in codes:
        y, v = g[row], h[row]
        scores, log = estimate(y,v,order,2.)
        w = plugin(y,y-v)
        scores["plugin"] = w*scores["supplied"]+(1.-w)*scores["direct"]
        scores["quarter"] = .25*scores["direct"]+.75*scores["supplied"]
        for key,value in scores.items():
            values.setdefault(key,[]).append(value)
        skipped.append(log[0]["rejected"]/n)
        discord.append(log[0]["pair_inconsistency"])
        gap.append(log[0]["max_gap"])
    skip_average = np.einsum("i,i->",mass,skipped)
    discarded = np.einsum("i,i->",mass,discord)
    for key,mat in values.items():
        e = np.array(mat)-mu
        loss = 2.*e.var(axis=1)
        risk = np.einsum("i,i->",mass,loss)
        bias = np.abs(np.einsum("i,ij->j",mass,e)).max()
        se = 0. if reps is None else loss.std(ddof=1)/np.sqrt(reps)
        if not np.isfinite((risk,bias,se,skip_average,discarded)).all():
            raise ArithmeticError("Invalid summary")
        if reps is None and null:
            if key != "plugin" and bias>1.e-11:
                raise ArithmeticError("Enumeration found a biased null estimate")
            if key=="pair" and risk>comp["best_pair"]/n+allowance+1.e-12:
                raise ArithmeticError("Oracle comparison failed")
            if key in ("direct","supplied"):
                expected = comp["actual" if key=="direct" else "auxiliary"]
                np.testing.assert_allclose(risk*n,expected,atol=1.e-13)
        yield dict(r1=r[0],r2=r[1],shift=shift,model=model,null=null,n=n,method=key,
                   exact=reps is None,paths=len(mass),pair_mse=risk,n_risk=n*risk,
                   se=se,n_se=n*se,bias=bias,main_skipped=skip_average,
                   main_discarded=discarded,max_gap=max(gap),
                   n_allowance=n*allowance if null else np.nan,**comp)


def sign_radii(n, last):
    # With H=0 the fitted coefficient is always one. Q=k and U=5k/8
    # for k nonzero signs in scalar units. The process ignores zeros.
    r,logs = grid(n)
    k = np.arange(last+1, dtype=float)[:,None]
    return (2.*(1.+r)*(logs+np.log1p(.625*k))+k/(4.*r)).min(1)


def recursion(n, pi, rho):
    """Sum the probability and two unnormalized moments of rejected signs.

    Condition on the binomial number of nonzero draws. Discard at most 1e-14
    of upper binomial probability. The estimates are bounded by 1. Therefore
    omission costs at most 4e-14 in raw MSE, before roundoff.
    """
    if n<=0 or not 0.<pi<=1. or not abs(rho)<=1.:
        raise ValueError("Invalid signed law")
    last = n if pi==1. else int(binom.isf(1.e-15,n,pi))
    omitted = float(binom.sf(last,n,pi))
    if not omitted<=1.e-14:
        raise ArithmeticError("Insufficient binomial coverage")
    weights = binom.pmf(np.arange(last+1),n,pi)
    np.testing.assert_allclose(weights.sum(),1.,rtol=1.e-10)
    b = sign_radii(n,last)
    mid = int(b[-1])+2
    # Rows at signed index s store P(S=s), E[V 1(S=s)], E[V^2 1(S=s)]
    # and E[R 1(S=s)]. S, V are the accepted and rejected sums. R counts
    # rejections of nonzero increments only. Impossible states are zero.
    v = np.zeros((2*mid+1,4))
    v[mid,0] = 1.
    u = np.zeros_like(v)
    totals = np.zeros(4)
    right, left = .5*(1.+rho), .5*(1.-rho)
    for k in range(last):
        width = min(k,int(b[k]))
        low,high = mid-width,mid+width
        # Accept a sign on the interval and move one position. At most
        # one more state at either side is reachable, by monotonicity.
        u[low-1:high] = left*v[low:high+1]
        u[high:high+2] = 0.
        u[low+1:high+2] += right*v[low:high+1]
        if width<k:
            for loc in (low-1,high+1):
                p,e,z,r = v[loc]
                u[loc] += (p,e+rho*p,z+2.*rho*e+p,r+p)
        v,u = u,v
        if weights[k+1]:
            totals += weights[k+1]*v[low-1:high+2].sum(axis=0)
    np.testing.assert_allclose(totals[0]+weights[0],1.,rtol=1.e-10)
    target = pi*rho
    mean = totals[1]/n
    mse = totals[2]/n**2-2.*mean*target+target**2*(totals[0]+weights[0])
    if mse < -1.e-12 or totals[3]<0.:
        raise ArithmeticError("Invalid dynamic moments")
    return mean, max(0.,mse), totals[3]/(n*pi), omitted


def signed(n, pi, rho):
    est,mse,skip,omit = recursion(n,pi,rho)
    theta = pi*rho
    var = (pi-theta**2)/n
    best = theta**2/(var+theta**2)
    scores = dict(pair=(est,mse))
    for key,w in dict(direct=1., model=0., half=.5, quarter=.25, oracle=best).items():
        scores[key] = w*theta, w*w*var+(1.-w)**2*theta**2
    if not rho:
        if abs(est)>1.e-12 or n**2*mse>27.+4.*np.log1p(n*pi)+4.*np.log1p(.625*n*pi):
            raise ArithmeticError("Signed null failed")
    for name,(prediction,risk) in scores.items():
        yield dict(n=n,pi=pi,rho=rho,method=name,truth=theta,expectation=prediction,
                   risk=risk,normalized=n*risk/pi,main_skipped=skip,omitted=omit)


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    rows = []
    for r,shift,model in [((.8,.4),0.,0.),((.8,.4),.4,.4),((.8,.4),.4,0.),
                          ((1.,1.),.4,.4),((0.,0.),0.,0.)]:
        rows.extend(example(r,shift,model,4))
    print("exact paths",len(rows),flush=True)
    for n in (32,128,512,2048):
        for shift,model in ((0.,0.),(.4,.4),(.4,0.)):
            rows.extend(example((.8,.4),shift,model,n,2048,[156,n]))
        print("samples",n,len(rows),flush=True)
    pd.DataFrame(rows).to_csv(dest/"stations.csv",index=False)
    result = []
    for n in (32,128,512,2048,8192,32768):
        for pi in (1.,.05):
            band = np.sqrt(2.*np.log(max(n*pi,1.))/(n*pi))
            grid_points = {0.,.25,.5,1.,*(min(1.,k*band) for k in (.5,1.,1.5,2.,3.))}
            for rho in sorted(grid_points):
                result.extend(signed(n,pi,rho))
            print("signs",n,pi,len(result),flush=True)
    df = pd.DataFrame(result)
    df.to_csv(dest/"signs.csv",index=False)
    df.loc[df.groupby(["n","pi","method"]).normalized.idxmax()].to_csv(
        dest/"grid_max.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--dest",type=Path,default=Path("results/edge_checks"))
    with threadpool_limits(1):
        main(p.parse_args().dest)
