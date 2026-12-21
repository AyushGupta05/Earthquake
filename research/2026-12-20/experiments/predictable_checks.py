"""P153. Exact comparisons for correlated groups, then a signed high-gain simulation."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.predictable import boundary, norms, paths


def exact(n=6):
    # In each independent group the two stations have marginal uniform
    # signs. Their correlation is unknown. Include an exact linear dependency.
    pair = np.array(list(product((-1.,1.), repeat=2)))
    seq = np.array(list(product(range(4), repeat=n)))
    obs = pair[seq]
    g = np.stack((obs[:,:,0], 2.*obs[:,:,1], obs[:,:,0]+2.*obs[:,:,1]), axis=2)/(2.*n)
    bound = np.sqrt(14.)/(2.*n)
    weights = np.full(g.shape[:2], bound**2)
    # A deliberately asymmetric test to expose the bias of using a
    # group's own evidence for its weight.
    log = np.log(1.+.95*obs.mean(2))[...,None]
    s = paths(g, weights, bound, log, 1./n)
    direct = g.sum(1)
    est = {k:np.einsum("ij,ijk->ik", w, g) for k,w in s.steps.items()}
    est["terminal"] = direct*s.terminal[:,None]
    est["observed"] = direct
    for corr in (-1.,-.9,0.,.8,1.):
        p = (1.+corr*pair.prod(1))*.25
        for tilt in (0.,.5):
            law = p*(1.+tilt*pair[:,0])
            mass = law[seq].prod(1)
            np.testing.assert_allclose(mass.sum(), 1.)
            theta = np.einsum("i,ij->j",mass,direct)
            for method,e in est.items():
                risk = np.einsum("i,ij,ik->jk",mass,e-theta,e-theta)
                level = {"quarter":.25, "root":np.sqrt(1./n), "observed":1.}.get(method,1./n)
                raw = np.einsum("i,ij,ik->jk",mass,direct-theta,direct-theta)
                slack = np.linalg.eigvalsh(level*raw-risk)[0]
                bias = norms(np.einsum("i,ij->j",mass,e)-theta)
                excess = norms(e-direct).max()-boundary(n*bound**2,bound,level)
                official = method != "terminal"
                if official and excess>1.e-10:
                    raise ArithmeticError("Distance bound failed")
                if official and tilt==0. and (slack < -1.e-10 or bias>1.e-10):
                    raise ArithmeticError("Null comparison failed")
                yield dict(n=n,corr=corr,tilt=tilt,states=int((mass>0.).sum()),
                           method=method,budget=level,bias=bias,mse=np.trace(risk),
                           raw_mse=np.trace(raw),slack=slack,excess=excess)


def sample(rng, n, pi, shift, count):
    """One order per draw. The true sign mean conditional on a hit is shift."""
    u = rng.random((count,n))
    signs = (u < pi*(1.+shift)/2.).astype(float)
    signs -= ((u >= pi*(1.+shift)/2.) & (u < pi))
    x = signs/n
    direct = x.sum(1)
    # Two product processes targeting departures in opposite directions.
    factors = np.stack((1.+.5*signs,1.-.5*signs), axis=2)
    v = np.full_like(x, pi/n**2)
    tau = 1./n
    s = paths(x[...,None], v, 1./n, np.log(factors), tau)
    e = {k:np.einsum("ij,ij->i",w,x) for k,w in s.steps.items()}
    mean = pi*shift
    noise = (pi-mean**2)/n
    d2 = np.square(direct)
    raw = np.einsum("ij,ij->i",x,x)
    ratio = np.divide(n*raw-d2, (n-1)*d2, out=np.ones_like(d2), where=d2>0.)
    e.update(terminal=direct*s.terminal, observed=direct, model=np.zeros(count),
             half=.5*direct, constant=np.sqrt(tau)*direct,
             plugin=direct*(1.-np.clip(ratio,0.,1.)),
             oracle=direct*(mean**2/(noise+mean**2)))
    # A full-sample two-sided test as a control. Its significance
    # threshold alone does not ensure the requested covariance budget.
    level = np.log(2./tau)
    cut = np.sqrt(2.*pi*level/n)+level/(3.*n)
    e["test"] = direct*(np.abs(direct)>cut)
    for name, w in s.steps.items():
        k = dict(quarter=.25, root=np.sqrt(tau)).get(name, tau)
        if np.any(abs(e[name]-direct) > boundary(pi/n,1./n,k)+1.e-10):
            raise ArithmeticError("Distance bound failed")
    return e,s.steps["main"].mean(1),s.terminal==1.


def experiment(n, pi, shift, reps):
    # The random stream is common across shifts at given n and prevalence.
    rng = np.random.default_rng([153, n, round(pi*1000)])
    estimates, weights, active = {},[],[]
    chunk = max(1,131072//n)
    for start in range(0,reps,chunk):
        e,w,hit = sample(rng,n,pi,shift,min(reps-start,chunk))
        for key,s in e.items():
            estimates.setdefault(key,[]).append(s)
        weights.append(w)
        active.append(hit)
    for name,values in estimates.items():
        pred = np.concatenate(values)
        mse = (pred-pi*shift)**2
        normalized = mse*(n/pi)
        yield dict(n=n,pi=pi,shift=shift,mean=pi*shift,reps=reps,method=name,
                   risk=mse.mean(),relative=normalized.mean(),
                   se=normalized.std(ddof=1)/np.sqrt(reps),
                   bias=pred.mean()-pi*shift,main_weight=np.concatenate(weights).mean(),
                   activated=np.concatenate(active).mean())


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(exact()).to_csv(dest/"exact.csv",index=False)
    rows = []
    for n in (32,128,512,2048,8192,32768):
        for pi in (1.,.05):
            band = np.sqrt(2.*np.log(n)/(n*pi))
            grid = sorted({0.,.25,.5,1.,*(min(1.,k*band) for k in (.5,1.,1.5,2.))})
            for shift in grid:
                rows.extend(experiment(n,pi,shift,2048 if n<8192 else 1024))
            print(n,pi,len(rows),flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(dest/"simulation.csv",index=False)
    worst = df.loc[df.groupby(["n","pi","method"]).relative.idxmax()]
    worst.to_csv(dest/"grid_max.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--dest",type=Path,default=Path("results/predictable_checks"))
    with threadpool_limits(1):
        main(p.parse_args().dest)
