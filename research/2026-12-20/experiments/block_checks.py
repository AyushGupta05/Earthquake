"""P149. Finite conditional checks and independent replications of the sparse law."""
import argparse
from itertools import permutations, product
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.block_guard import GroupEvidence, evidence, parts, penalty
from experiments.pairing_limits import N, X, Z, probability, rules


DRAWS = 8192


def summaries(x,z,target=None):
    """Exact block statistics for G = X Z', independently for each sample."""
    rows,n = x.shape
    def totals(a):
        return np.sum(a,axis=1,dtype=float)
    actual = totals(x*z)/n
    pool = (totals(x)/n)*(totals(z)/n)
    loc,v,largest = [np.zeros(rows) for _ in range(3)]
    start = 0
    for size,count in parts(n,target):
        end = start+size*count
        def sum_blocks(a):
            return a[:,start:end].reshape(rows,count,size).sum(-1,dtype=float)
        sx,sz,mass = sum_blocks(x),sum_blocks(z),sum_blocks(abs(z))
        var = (size-sx*sx/size)*(mass-sz*sz/size)/((size-1)*n*n)
        limit = np.minimum((size-1)*np.sqrt(var),2.*size/n*(mass>0.))
        loc += totals(sx*sz)/(size*n)
        v += totals(var)
        largest = np.maximum(largest,limit.max(1))
        start = end
    return GroupEvidence(n,actual,pool,loc,v,largest)


def exact_risks(n,pi):
    ids = np.array(list(product(range(6),repeat=n)),int)
    p = np.prod(probability(pi,0.)[ids],axis=1)
    np.testing.assert_allclose(p.sum(),1.,atol=1.e-12,rtol=0.)
    for name,target in (("groups",None),("pairs",2),("global",n)):
        h = summaries(X[ids],Z[ids],target)
        for eta in (1.,penalty(n)):
            result,reject,_,_ = h.choose(eta)
            energy = np.sum(p*(result-h.product)**2)
            difference = np.sum(p*(h.observed-h.product)**2)
            allowed = eta*eta*difference/n
            risk = np.sum(p*result**2)
            if energy>allowed+1.e-12 or risk>(1.+eta)**2*pi/n**2+1.e-12:
                raise AssertionError("Null guarantee failed")
            yield dict(n=n,pi=pi,target=name,eta=eta,reject=np.sum(p*reject),
                       budget=allowed,energy=energy,risk=risk,product=pi/n**2)


def check_conditional(mat,target,eta):
    n = len(mat)
    h = evidence(mat,target)
    groups = []
    start = 0
    for b,count in parts(n,target):
        for _ in range(count):
            groups.append(list(permutations(range(start,start+b))))
            start += b
    order = np.array([np.concatenate(p) for p in product(*groups)])
    z = mat[np.arange(n),order].mean(axis=1)
    np.testing.assert_allclose([z.mean(),z.var()],[h.local_product,h.variance],
                                atol=1.e-11,rtol=1.e-11)
    many = GroupEvidence(n,z,h.product,h.local_product,h.variance,h.maximum)
    point,reject,_,_ = many.choose(eta)
    energy = np.mean((point-h.product)**2)
    budget = eta*eta*np.mean((z-h.product)**2)/n
    if energy>budget+1.e-12:
        raise ArithmeticError("Local permutation bound violated")
    return dict(n=n,target=target,eta=eta,permutations=len(order),reject=reject.mean(),
                energy=energy,budget=budget)


def checks():
    rng = np.random.default_rng(149)
    for n in range(2,9):
        for j in range(5):
            mat = rng.integers(-3,5,(n,n)).astype(float)
            if j==0:
                mat = mat[:,[0]]+mat[[0],:]
            for b in set((2,3,n)):
                for eta in (1.,penalty(n)):
                    yield dict(case=j,**check_conditional(mat,b,eta))


def draw(rng,count,n,pi,rho):
    # X is a uniform sign. W = X*Z is independent of X.
    x = rng.integers(0,2,size=(count,n),dtype=np.int8)*2-1
    u = rng.random((count,n))
    w = (u<.5*pi*(1.+rho)).astype(np.int8)-(u>=1.-.5*pi*(1.-rho)).astype(np.int8)
    return x,x*w


def compare(n,den,i,rho,draws=DRAWS):
    pi = 1./den
    rng = np.random.default_rng([149,n,den,i])
    estimates,stats = {},{}
    rows = max(1,min(draws,2**20//n))
    for start in range(0,draws,rows):
        x,z = draw(rng,min(rows,draws-start),n,pi,rho)
        state = np.stack([((x==a)&(z==b)).sum(1) for a,b in zip(X,Z)],axis=1)
        pred,_,_ = rules(state,n,pi,rho)
        for key,target in (("block",None),("pairs",2),("global",n)):
            info = summaries(x,z,target)
            np.testing.assert_allclose(info.observed,pred["observed"],atol=1.e-13,rtol=0.)
            np.testing.assert_allclose(info.product,pred["product"],atol=1.e-13,rtol=0.)
            for tag,eta in (("_one",1.),("",penalty(n))):
                name = key+tag
                pred[name],used,radius,alpha = info.choose(eta)
                stats.setdefault(name,[]).append(np.column_stack((used,radius,alpha)))
        for method,y in pred.items():
            estimates.setdefault(method,[]).append((y-pi*rho)**2*n/pi)
    for name,lst in estimates.items():
        vals = np.concatenate(lst)
        if len(vals)!=draws or not np.isfinite(vals).all():
            raise ArithmeticError("Incomplete simulation")
        extra = {}
        if name in stats:
            use,q,level = np.concatenate(stats[name]).mean(0)
            extra = dict(reject=use,radius=q,level=level)
        yield dict(n=n,pi=pi,case=i,rho=rho,draws=draws,method=name,
                   relative_risk=vals.mean(),se=vals.std(ddof=1)/np.sqrt(draws),
                   absolute_risk=vals.mean()*pi/n,**extra)


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    start = monotonic()
    with threadpool_limits(1):
        pd.DataFrame(checks()).to_csv(dest/"conditional.csv",index=False)
        pd.DataFrame([z for n in range(3,7) for pi in (1.,.125)
                      for z in exact_risks(n,pi)]).to_csv(dest/"null.csv",index=False)
        records = []
        for den in (1,8):
            for n in N:
                r = np.sqrt(den*np.log(n)/2./n)
                for i,rho in enumerate((0.,.05,.25,.75,1.,min(1.,r),min(1.,2.*r))):
                    records.extend(compare(n,den,i,rho))
                print(n,den,len(records),round(monotonic()-start,2),flush=True)
        pd.DataFrame(records).to_csv(dest/"simulation.csv",index=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest",type=Path,default=Path("results/block_guard"))
    main(parser.parse_args().dest)
