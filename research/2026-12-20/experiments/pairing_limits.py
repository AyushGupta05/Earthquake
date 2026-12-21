"""P148. Exact and Monte Carlo tests of adaptation under rare dependence."""
import argparse
from itertools import combinations
from math import lgamma
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.pairing_guard import matrix_stats, orbit, soft, threshold


X = np.array([-1.,-1.,-1.,1.,1.,1.])
Z = np.tile([-1.,0.,1.],2)
REPEATS = 65536
N = (32,128,512,2048,8192,32768)


def probability(pi,rho):
    if not (0.<pi<=1. and -1.<=rho<=1.):
        raise ValueError("Invalid probability law")
    return np.where(Z==0.,1.-pi,.5*pi)*.5*(1.+rho*X*Z)


def enumerate_counts(n,pr):
    """All six-cell multinomial tables. Only for small integer sample sizes."""
    states = np.array([np.diff((-1,*b,n+5))-1 for b in combinations(range(n+5),5)])
    valid = (states[:,pr==0.]==0).all(1)
    states = states[valid]
    logfact = np.array([lgamma(i+1.) for i in range(n+1)])
    logp = np.log(pr,where=pr>0.,out=np.zeros_like(pr))
    p = np.exp(logfact[-1]+np.sum(states*logp,axis=1)-logfact[states].sum(1))
    np.testing.assert_allclose(p.sum(),1.,atol=1.e-13,rtol=0.)
    return states,p


def rules(state,n,pi,rho):
    """Closed forms for each estimator. Only 'oracle' uses the true joint law."""
    x,z,g,u,v = (np.sum(state*basis,axis=1)/n for basis in (X,Z,X*Z,Z*Z,X*Z*Z))
    b = x*z
    # E[C] = Cov(A,D). C is the realized incident sum of P145.
    c = (z*z+x*v-2.*g*b-u+g*g)/(n-2)
    d = b-g
    rate = np.divide(-c,d*d,where=d!=0.,out=np.zeros_like(c)).clip(0.,1.)
    m = pi*rho
    optimal = (pi-m*m)/(pi+(n-2.+2./n)*m*m)
    var = (1.-x*x)*np.maximum(0.,u-z*z)/(n-1.)
    def extremes(basis,avg):
        lo = np.min(np.where(state>0,basis,np.inf),axis=1)
        hi = np.max(np.where(state>0,basis,-np.inf),axis=1)
        return hi-lo,np.maximum(avg-lo,hi-avg)
    dx,ax = extremes(X,x)
    dz,az = extremes(Z,z)
    proxy = np.minimum(dx*dx*u,dz*dz)/(2.*n)
    t = threshold(n,var,proxy,ax*az)
    return dict(observed=g,product=b,half=.5*(b+g),oracle=g+optimal*d,
                P145_single=g+rate*d,guard=soft(g,b,t),
                hard=np.where(abs(d)>t,g,b)),c,t


def lower(n,pi,rho,null_factor=4.):
    term = abs(pi*rho)-np.sqrt(null_factor*pi)*np.exp(
        min(60.,.5*n*np.log1p(pi*rho*rho)))/n
    return max(0.,term)**2


def study(n,den,i,rho,exact):
    pi = 1./den
    m = pi*rho
    pr = probability(pi,rho)
    if exact:
        states,w = enumerate_counts(n,pr)
    else:
        states = np.random.default_rng([148,n,den,i]).multinomial(n,pr,size=REPEATS)
        w = np.full(REPEATS,1./REPEATS)
    pred,c,t = rules(states,n,pi,rho)
    if exact:
        d = pred["product"]-pred["observed"]
        np.testing.assert_allclose(np.sum(w*c),-(n-1.)/n**2*(pi-m*m),atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(np.sum(w*d*d),(n-1.)/n**2*(pi+(n-2.+2./n)*m*m),
                                   atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(np.sum(w*pred["observed"]),m,atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(np.sum(w*pred["product"]),m/n,atol=1.e-12,rtol=0.)
        if rho==0.:
            risk = np.sum(w*pred["guard"]**2)
            if risk>4.*pi/n**2+1.e-12:
                raise ArithmeticError("Null risk bound broken")
    for method,point in pred.items():
        loss = (point-m)**2*n/pi
        error = 0. if exact else loss.std(ddof=1)/np.sqrt(len(loss))
        yield dict(n=n,pi=pi,case=i,rho=rho,method=method,relative_risk=np.sum(w*loss),
                   se=error,absolute_risk=np.sum(w*loss)*pi/n,
                   lower_null4=lower(n,pi,rho)*n/pi,exact=exact,draws=len(loss),
                   mean_radius=np.sum(w*t),
                   changed_from_product=np.sum(w*(abs(point-pred["product"])>1.e-12)))


def examples():
    rng = np.random.default_rng(148)
    for n in range(2,8):
        for case in range(15):
            mat = rng.integers(-5,6,size=(n,n)).astype(float)
            if case==0:
                mat = mat[:,[0]]+mat[[0],:]
            if case==1:
                mat[1:,:] = 0.
            if case==2:
                mat = np.eye(n)
            if case==3:
                mat[:] = .1
            a,b,v,s,h = matrix_stats(mat)
            vals,exact,t = orbit(mat)
            np.testing.assert_allclose([vals.mean(),vals.var(),vals[0]],[b,v,a],atol=1.e-12,rtol=0.)
            moved = soft(vals,b,exact)
            loss = np.mean((moved-b)**2)
            certified = np.mean((soft(vals,b,t)-b)**2)
            np.testing.assert_allclose(loss,v/n,atol=1.e-12,rtol=0.)
            if (exact>t+1.e-10 or certified>v/n+1.e-12
                    or np.max(abs(vals-b))>(n-1)*np.sqrt(v)+1.e-10):
                raise ArithmeticError("Permutation bound violated")
            if exact>1.e-8 and np.mean((soft(vals,b,.99*exact)-b)**2)<=v/n:
                raise ArithmeticError("Smaller uniform adjustment succeeded")
            other = -2.*mat[rng.permutation(n)][:,rng.permutation(n)]
            _,other_exact,other_t = orbit(other)
            np.testing.assert_allclose([2.*exact,2.*t],[other_exact,other_t],
                                       atol=1.e-10,rtol=0.)
            yield dict(n=n,case=case,variance=v,proxy=s,max_centered=h,
                       exact=exact,threshold=t,budget=v/n,used=loss,conservative=certified)


def reversal(p,rho):
    """Rows are positive context, negative context and ordinary context."""
    if not 0.<p<.5 or not 0.<=rho<=1.:
        raise ValueError("Use 0 < p < 1/2 and 0 <= rho <= 1")
    px = np.array([p/2.,p/2.,1.-p])
    pr = p*np.array([1.-rho,1.+rho,1.])
    joint = px[:,None]*np.column_stack((1.-pr,pr))
    # Shift by 4 gives T=6. Either nonzero context starts one unit higher.
    y = np.array([1.,1.,0.])[:,None]+np.array([0.,1.])[None,:]+4.
    r = np.array([.25,.75,0.])[:,None]+4.
    q = np.array([.75,.50,0.])[:,None]+4.
    gain = abs(r-y)-abs(q-y)
    return joint,np.sum(joint*gain),np.sum(joint*gain*(y>=6.))


def signs():
    for n in [32,128,512,2048,8192,32768,131072,524288,2097152]:
        p = float(n)**(-.75)
        a,u,g = reversal(p,0.)
        b,v,h = reversal(p,1.)
        np.testing.assert_allclose(a.sum(0),b.sum(0),atol=1.e-15,rtol=0.)
        np.testing.assert_allclose(a.sum(1),b.sum(1),atol=1.e-15,rtol=0.)
        tv = .5*np.sum(abs(a-b))
        np.testing.assert_allclose([u,v,g,h,tv],[p/8,p/8,p*p/8,-p*p/4,p*p],atol=1.e-15,rtol=0.)
        # Under independence B = mean(a(X))*mean(U) for a in {.5,-.25,0}.
        ratio = ((1.+(10.-p)/(n*p))*(1.+(1.-p)/(n*p))-1.)
        yield dict(n=n,p=p,high_probability=p*p,no_observed=(1.-p*p)**n,
                   no_crossed=2.*(1.-p)**n-(1.-p)**(2*n),
                   ordinary=u,gain_independent=g,gain_dependent=h,
                   relative_product_mse=ratio,relative_observed_mse=(10.-p*p)/(n*p*p),
                   tv_bound=n*tv,sign_error_lower=(1.-n*tv)/2.)


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        pd.DataFrame(examples()).to_csv(dest/"verification.csv",index=False)
        pd.DataFrame(signs()).to_csv(dest/"reversal.csv",index=False)
        for exact,ns in ((True,(4,8,12,16)),(False,N)):
            rows = []
            for den in (1,8):
                for n in ns:
                    for i,rho in enumerate((0.,.05,.25,.75,1.,min(1.,np.sqrt(den*np.log(n)/2./n)))):
                        rows.extend(study(n,den,i,rho,exact))
            df = pd.DataFrame(rows)
            df.to_csv(dest/("exact.csv" if exact else "simulation.csv"),index=False)
            print(exact,len(rows),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest",type=Path,default=Path("results/pairing_guard"))
    main(p.parse_args().dest)
