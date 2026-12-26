"""P150. Enumerated vector risks, a nonempty rejection example and signed alternatives."""
from itertools import combinations_with_replacement, permutations
from math import comb, factorial
from pathlib import Path
from time import monotonic
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.block_checks import draw, summaries
from experiments.block_guard import GroupEvidence, parts
from experiments.menu_covariance import BETA, ETA, dense, estimate
from experiments.pairing_limits import N, X, Z, rules


def assignments(p,n):
    for ix in combinations_with_replacement(range(len(p)),n):
        weights = np.bincount(ix,minlength=len(p))
        probability = factorial(n)*np.prod(np.asarray(p)[list(ix)])
        for size in weights:
            probability /= factorial(int(size))
        yield np.array(ix),probability


def vector_risks(n,prob_x,prob_u,g):
    """Average the actual vector rule over product samples, including all pairings.

    The companion cannot reject on these small samples, so its randomness
    has no effect. Every assignment is checked for this property.
    """
    if n not in (2,3,4):
        raise ValueError("Expected the small enumeration")
    target = np.einsum("i,j,ijp->p",prob_x,prob_u,g)
    total = 0.
    means = {"observed":0.,"product":0.,"P150":0.}
    risks = means.copy()
    p = len(target)
    kw = np.zeros((2,p,p))
    for xs,px in assignments(prob_x,n):
        for us,pu in assignments(prob_u,n):
            for perm in permutations(range(n)):
                values = g[xs[:,None],us[list(perm)][None,:]]
                scale = px*pu/factorial(n)
                pred,info = estimate(values,np.arange(n))
                if info["rejects"] or info["companion"]:
                    raise ArithmeticError("Companion must be integrated explicitly")
                obs = dense(values)
                kw += scale*np.stack([obs.k,obs.w])
                total += scale
                for key in risks:
                    delta = pred[key]-target
                    means[key] += scale*delta
                    risks[key] += scale*np.outer(delta,delta)
    np.testing.assert_allclose(total,1.,atol=1.e-10,rtol=0.)
    for key,mean in means.items():
        np.testing.assert_allclose(mean,0.,atol=1.e-10)
    a,b,z = [risks[k] for k in ("observed","product","P150")]
    np.testing.assert_allclose(kw[0],a-b,atol=1.e-10)
    np.testing.assert_allclose(2.*b-2.*kw[1],b-kw[0]/(n-1),atol=1.e-10)
    old,new = (np.linalg.eigvalsh(t-z).min() for t in (a,2.*b))
    if min(old,new)<-1.e-10:
        raise AssertionError("A fixed combination violated the null risk bound")
    return dict(n=n,dimension=p,observed=np.trace(a),product=np.trace(b),
                estimate=np.trace(z),slack_observed=old,slack_double=new,
                bias=max(float(abs(mu).max()) for mu in means.values()))


def active_energy(b,m):
    """Balanced blocks of opposite signs. Convolve the exact hypergeometric laws."""
    n = b*m
    if b%2 or parts(n)!=((b,m),):
        raise ValueError("Need even equal blocks of the prescribed size")
    p = np.array([comb(b//2,j)**2/comb(b,b//2) for j in range(b//2+1)])
    dist = np.ones(1)
    for _ in range(m):
        dist = np.convolve(dist,p)
    np.testing.assert_allclose(dist.sum(),1.,atol=1.e-12,rtol=0.)
    actual = 4.*np.arange(len(dist))/n-1.
    signs = np.tile([-1.,1.],n//2)[None,:]
    info = summaries(signs,signs)
    table = GroupEvidence(n,actual,info.product,info.local_product,info.variance,info.maximum)
    pred,reject,_,_ = table.choose(ETA)
    second = np.sum(dist*actual**2)
    np.testing.assert_allclose(second,info.variance.item(),atol=1.e-13)
    energy = np.sum(dist*pred**2)
    budget = ETA**2*second/n
    if not 0.<energy<=budget:
        raise AssertionError("Expected a nonempty rejection region within the budget")
    return dict(n=n,size=b,blocks=m,rejection=dist[reject].sum(),energy=energy,
                budget=budget,fraction=energy/budget)


def signed(x,z,companion):
    """Vectorized scalar instance, G_ij = X_i Z_j with X_i a sign."""
    n = x.shape[1]
    obs,other = summaries(x,z),summaries(x,companion)
    vx,vz = 1.-x.mean(1)**2,abs(z).mean(1)-z.mean(1)**2
    k = vx*vz/(n-1)
    w = (vx*z.mean(1)**2+vz*x.mean(1)**2)/(2.*(n-1))
    c = np.minimum(BETA*np.sqrt(np.divide(w,k,out=np.zeros_like(k),where=k>0.)),1.)
    d = np.sqrt(2./n)*ETA
    s = (1.-d)/(1.+d)
    a,b = obs.observed,obs.product
    v,mask,_,_ = obs.choose(ETA)
    v2,mask2,_,_ = other.choose(ETA)
    y = v-v2
    return dict(P150=b+y+s*c*(a-b-y),linear=b+c*(a-b),centered=b+y,
                block=obs.choose()[0],block_one=obs.choose(1.)[0]),mask,mask2,c


def simulate(n,den,index,rho,draws=4096):
    pi = 1./den
    rng = np.random.default_rng([150,n,den,index])
    batch = max(1,min(draws,2**19//n))
    values,logs = {},[]
    for start in range(0,draws,batch):
        x,z = draw(rng,min(batch,draws-start),n,pi,rho)
        extra,r,r2,c = signed(x,z,rng.permuted(z,axis=1))
        state = np.stack([((x==a)&(z==b)).sum(1) for a,b in zip(X,Z)],axis=1)
        baselines,_,_ = rules(state,n,pi,rho)
        logs.append(np.column_stack((r,r2,c)))
        for key,vector in {**baselines,**extra}.items():
            values.setdefault(key,[]).append(np.square(vector-pi*rho)*n/pi)
    real,aux,coeff = np.concatenate(logs).mean(0)
    for key,parts_ in values.items():
        vals = np.concatenate(parts_)
        if not np.isfinite(vals).all() or vals.shape!=(draws,):
            raise ArithmeticError("Incomplete simulation")
        row = dict(n=n,pi=pi,case=index,rho=rho,draws=draws,method=key,
                   relative_risk=vals.mean(),se=vals.std(ddof=1)/np.sqrt(draws),
                   risk=vals.mean()*pi/n)
        if key=="P150":
            row.update(reject=real,companion=aux,coefficient=coeff)
        yield row


def main(dest):
    start = monotonic()
    dest.mkdir(exist_ok=True,parents=True)
    rng = np.random.default_rng(150)
    records = []
    with threadpool_limits(1):
        for i in range(2):
            g = rng.normal(size=(3,3,4))
            if i:
                g[:,:,3] = g[:,:,1]-.2*g[:,:,2]
            for n in (2,3,4):
                result = vector_risks(n,[.125,.375,.5],[.25,.625,.125],g)
                records.append(dict(case=i,**result))
                print(i,n,round(monotonic()-start,2),flush=True)
        pd.DataFrame(records).to_csv(dest/"null.csv",index=False)
        pd.DataFrame([active_energy(*v) for v in ((6,64),(8,192),(8,320),(10,1400))]).to_csv(
            dest/"conditional.csv",index=False)
        sims = []
        for den in (1,8):
            for n in N:
                r = np.sqrt(den*np.log(n)/2./n)
                for i,rho in enumerate((0.,.05,.25,.75,1.,min(1.,r),min(1.,2.*r))):
                    sims.extend(simulate(n,den,i,rho))
                print(n,den,len(sims),round(monotonic()-start,2),flush=True)
        pd.DataFrame(sims).to_csv(dest/"simulation.csv",index=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest",type=Path,default=Path("results/menu_checks"))
    main(parser.parse_args().dest)
