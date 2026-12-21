"""P159. Enumerate the full panel chain, then compare its risk with a two-row calculation."""
from argparse import ArgumentParser
from itertools import product,permutations
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits


def matchings(n):
    """All distinct uniform matchings for small n, ignoring left/right and pair order."""
    if n not in range(2,7):
        raise ValueError("Use two through six rows")
    out = set()
    for ix in permutations(range(n)):
        out.add(tuple(sorted(tuple(sorted(ix[j:j+2])) for j in range(0,n-1,2))))
    return sorted(out)


def operator(n, f):
    """All labeled n-record states, even when labels or inputs repeat."""
    f = np.asarray(f,float)
    u,v = f.shape
    if not np.isfinite(f).all() or np.any(f<=0.) or (u*v)**n>10000:
        raise ValueError("Positive small tables required")
    base = u*v
    pairs = matchings(n)
    z = np.array(list(product(range(base),repeat=n)))
    x,y = z//v,z%v
    size = len(z)
    rows = np.arange(size)
    factor = base**np.arange(n-1,-1,-1)
    i,j,weights = [],[],[]
    for matching in pairs:
        for decisions in product((False,True),repeat=len(matching)):
            next_y = y.copy()
            mass = np.full(size,1./len(pairs))
            for switch,(a,b) in zip(decisions,matching):
                fixed = f[x[:,a],y[:,a]]*f[x[:,b],y[:,b]]
                moving = f[x[:,a],y[:,b]]*f[x[:,b],y[:,a]]
                mass *= (moving if switch else fixed)/(moving+fixed)
                if switch:
                    next_y[:,[a,b]] = y[:,[b,a]]
            i.append(rows)
            j.append((x*v+next_y)@factor)
            weights.append(mass)
    m = coo_matrix((np.concatenate(weights),(np.concatenate(i),np.concatenate(j))),
                   shape=(size,size)).tocsr()
    np.testing.assert_allclose(np.asarray(m.sum(1)).ravel(),1.,atol=1.e-13)
    return z,m


def energy(p,f):
    """H in a population-orthonormal basis of cell indicators."""
    count = p.size
    k = p.shape[1]
    basis = np.eye(count)/np.sqrt(p.ravel())
    h = np.zeros((count,count))
    for a,b in product(range(count),repeat=2):
        i,x = divmod(a,k)
        j,y = divmod(b,k)
        delta = basis[a]+basis[b]-basis[i*k+y]-basis[j*k+x]
        switch = f[i,y]*f[j,x]/(f[i,y]*f[j,x]+f[i,x]*f[j,y])
        h += p[i,x]*p[j,y]*switch*np.outer(delta,delta)/4.
    return h


def polynomial(length, eig):
    val = np.zeros_like(eig)
    for d in range(length-1,0,-1):
        val = (val+2.*(length-d))*eig
    return (val+length)/length**2


def exact(n,p,f,name,maximum=256):
    """Compare all centered linear contrasts jointly in the orthonormal coordinates."""
    p,f = np.asarray(p,float),np.asarray(f,float)
    np.testing.assert_allclose(p.sum(),1.)
    ratio = p/f
    np.testing.assert_allclose(ratio,ratio[:,[0]]*ratio[[0],:]/ratio[0,0])
    z,m = operator(n,f)
    prob = p.ravel()[z].prod(1)
    pm = m.multiply(prob[:,None])
    balance = np.max(np.abs((pm-pm.T).data),initial=0.)
    if balance>1.e-13:
        raise ArithmeticError("Violated detailed balance")
    h = energy(p,f)
    eig,b = np.linalg.eigh(h)
    keep = eig>1.e-10
    if keep.sum()!=(p.shape[0]-1)*(p.shape[1]-1) or eig[-1]>1.+1.e-10:
        raise ArithmeticError("Unexpected interaction subspace")
    gamma = eig[keep].min()
    ratio = p/(p.sum(0)*p.sum(1)[:,None])
    sufficient = ratio.min()**2/(2.*ratio.max())
    if gamma<sufficient-1.e-10:
        raise ArithmeticError("Invalid lower bound")
    beta = 2.*(n//2)/n
    dim = p.size
    root = np.sqrt(p.ravel())
    J = ((np.eye(dim)/root)[z]-root).sum(1)/np.sqrt(n)
    np.testing.assert_allclose(np.einsum('i,ij->j',prob,J),0.,atol=1.e-12)
    identity = np.eye(dim)-np.outer(root,root)
    np.testing.assert_allclose(np.einsum('ij,jk->ik',(J.T*prob),J),identity,atol=1.e-12)
    K = np.eye(dim)-beta*h
    error = m@J-np.einsum('ij,jk->ik',J,K)
    np.testing.assert_allclose(np.einsum('ij,jk->ik',(error.T*prob),J),0.,atol=1.e-12)
    np.testing.assert_allclose(np.einsum('ij,jk->ik',(error.T*prob),error),
                               beta**2/(n-1)*(h-h@h),atol=1.e-12)
    # Given unordered margins, average over labeled assignments. Here
    # the statistic is invariant to joint row order.
    x,y = z//p.shape[1],z%p.shape[1]
    _,tags = np.unique(np.hstack([np.sort(x,axis=1),np.sort(y,axis=1)]),axis=0,return_inverse=True)
    cond = np.zeros((tags.max()+1,dim))
    np.add.at(cond,tags,prob[:,None]*J)
    prob0 = np.bincount(tags,weights=prob)
    cond /= prob0[:,None]
    oracle = np.einsum('ij,jk->ik',(cond.T*prob0),cond)
    plus = identity-b[:,keep]@b[:,keep].T
    floor = np.linalg.eigvalsh(oracle-plus).min()
    if floor< -1.e-10:
        raise ArithmeticError("Invariant variance below the additive projection")
    v = b[:,keep]
    bound = 1./(gamma*(n-1))
    previous = identity
    corr = J.copy()
    running = identity.copy()
    result = np.zeros((dim,dim))
    for length in range(1,maximum+1):
        # Increment of the sum over all ordered pairs of times in a path.
        result += running
        current = result/length**2
        if np.linalg.eigvalsh(previous-current).min()< -1.e-10:
            raise ArithmeticError("Loss increased")
        if np.linalg.eigvalsh(current-oracle).min()< -1.e-10:
            raise ArithmeticError("Loss below conditional expectation")
        previous = current.copy()
        spec = polynomial(length,1.-beta*eig[keep])
        approx = plus+(v*spec)@v.T
        gap = np.max(np.abs(np.linalg.eigvalsh(current-approx)))
        if gap>bound+1.e-10:
            raise ArithmeticError("Uniform spectral bound failed")
        if length in (1,2,4,8,16,32,64,128,256) or length==maximum:
            yield dict(name=name,n=n,states=len(prob),length=length,interactions=keep.sum(),
                       gamma=gamma,lower=sufficient,balance=balance,oracle_floor=floor,
                       exact=np.trace(v.T@current@v)/keep.sum(),
                       two_row=np.mean(spec),conditional=np.trace(v.T@oracle@v)/keep.sum(),
                       max_error=gap,bound=bound)
        corr = m@corr
        lag = np.einsum('ij,jk->ik',(J.T*prob),corr)
        running += lag+lag.T


def signed(n,delta,used,length):
    """The sign example at an arbitrary assumed association, correct or wrong."""
    f = 1.+used*np.array([[1.,-1.],[-1.,1.]])
    p = .25*(1.+delta*np.array([[1.,-1.],[-1.,1.]]))
    z,m = operator(n,f)
    prob = p.ravel()[z].prod(1)
    g = np.where(z//2==z%2,1.,-1.).mean(1)
    h = np.prod(np.column_stack([(1.-2*(z//2)).mean(1),(1.-2*(z%2)).mean(1)]),axis=1)
    np.testing.assert_allclose(np.sum(prob*g),delta,atol=1.e-13)
    np.testing.assert_allclose(np.sum(prob*h),delta/n,atol=1.e-13)
    # E of the sum and squared sum for the first j states conditional
    # on the initial state. No iid approximation to successive states.
    first,second,squares = np.zeros((3,len(z)))
    for _ in range(length):
        future = m@first
        second = g**2+2.*g*future+m@second
        squares = g**2+m@squares
        first = g+future
    mean = np.sum(prob*first)/length
    mse = np.sum(prob*second)/length**2-2.*delta*mean+delta**2
    disp = np.sum(prob*squares)/length-np.sum(prob*second)/length**2
    initial = (1.-delta**2)/n
    if delta==used:
        np.testing.assert_allclose([mean,initial-mse],[delta,disp],atol=1.e-11)
    return dict(n=n,delta=delta,used=used,length=length,mean=mean,bias=mean-delta,
                mse=mse,initial=initial,reduction=initial-mse,dispersion=disp)


def insertion(f,cells,new,values):
    """Condition on input rows and distinguish even identical label tokens."""
    f = np.asarray(f,float)
    cells = np.asarray(cells,int)
    n = len(f)
    ix = np.array(list(permutations(range(n))))
    if len(ix)!=factorial(n):
        raise ArithmeticError("Missing assignments")
    rows = np.arange(n)
    likelihood = f[rows,cells[ix]].prod(1)
    ratio = f[:,[new]]/f
    coeff = 1./ratio.sum(0)
    v = (ratio*coeff)[rows,cells[ix]]
    left = np.einsum('i,ij,jk->k',likelihood/likelihood.sum(),v,values)
    right = np.zeros(values.shape[1])
    for token,old in enumerate(cells):
        replacement = cells.copy()
        replacement[token] = new
        weights = f[rows,replacement[ix]].prod(1)
        # Locate this particular token, even if new also occurs in the panel.
        position = np.argmax(ix==token,axis=1)
        conditional = np.einsum('i,ij->j',weights/weights.sum(),values[position])
        right += coeff[old]*(weights.sum()/likelihood.sum())*conditional
    np.testing.assert_allclose(left,right,atol=2.e-12)
    return left,right


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    parity = np.array([[1.,-1.],[-1.,1.]])
    rows = []
    for delta in (0.,.4,.8,.98):
        f = 1.+delta*parity
        for n in (2,3,4,5,6):
            rows.extend(exact(n,.25*f,f,f"sign_{delta}"))
        print(delta,len(rows),flush=True)
    f = np.array([[.25,.8,.31],[.8,.1,.23]])
    for tilt in (1.,.02):
        p = f*np.array([2.,1.,tilt])*np.array([[.9],[.25]])
        p /= p.sum()
        for n in (3,4,5):
            rows.extend(exact(n,p,f,f"shift_{tilt}"))
    pd.DataFrame(rows).to_csv(dest/"spectra.csv",index=False)
    signs = [signed(4,a,b,L) for a in (0.,.4,.8) for b in (a,0.,-.5,.8)
             for L in (1,2,4,8,16,64,256)]
    pd.DataFrame(signs).drop_duplicates().to_csv(dest/"signs.csv",index=False)
    rng = np.random.default_rng(159)
    rows = []
    for n in (2,3,4,5,6):
        for k in range(8):
            f = rng.uniform(.02,.98,(n,5))
            labels = rng.integers(0,4,n)
            a,b = insertion(f,labels,4,rng.normal(size=(n,8)))
            rows.append(dict(n=n,draw=k,assignments=factorial(n),difference=np.max(abs(a-b))))
    pd.DataFrame(rows).to_csv(dest/"insertion.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--dest",type=Path,default=Path("results/assignment_checks"))
    with threadpool_limits(1):
        main(parser.parse_args().dest)
