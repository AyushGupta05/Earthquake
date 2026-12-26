"""P134. Compare the compact Hall formulation to the full pair transport."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from experiments.pair_bounds import bounds, regret


def direct(row,col,good,bad):
    """Keep the ordered atoms unmerged. Require the lowest overlap at each vertex."""
    row,col = np.asarray(row),np.asarray(col)
    p = np.concatenate([good,bad]).astype(float)
    isgood = np.arange(len(p))<len(good)
    ix = np.flatnonzero(p>0.)
    j = ix%len(row)
    m = p[ix]/p[ix].sum()
    n = len(m)
    identity = np.eye(n)
    eq = [np.repeat(identity,n,axis=1),np.tile(identity,(1,n))]
    rhs = [m,m]
    for axis in [row[j],col[j]]:
        for k in np.unique(axis):
            active = axis==k
            eq.append(np.outer(active,active).reshape(1,-1))
            rhs.append([max(0.,2*m[active].sum()-1.)])
    a,b = np.vstack(eq),np.concatenate(rhs)
    objective = np.outer(isgood[ix],~isgood[ix]).ravel().astype(float)
    out = []
    for s in [1.,-1.]:
        ans = linprog(s*objective,A_eq=a,b_eq=b,bounds=(0,None),method="highs")
        if not ans.success or np.abs(np.einsum("ij,j->i",a,ans.x)-b).max()>1.e-7:
            raise ArithmeticError("Infeasible atom coupling")
        out.append(float(s*ans.fun))
    return out


def instances(count,seed):
    # The two opposite diagonals have to stay within their colors.
    yield "parity",[0,0,1,1],[0,1,0,1],[1,0,0,1],[0,1,1,0]
    # A four-corner obstruction. Each of the first four entries has mass .15.
    yield "rectangle",[0,0,1,1,2,3],[0,1,0,1,2,3],[3,0,0,3,4,0],[0,3,3,0,0,4]
    for g,b in product(range(3),repeat=2):
        if g or b:
            yield "one",[0],[0],[g],[b]
    for a in product(range(3),repeat=4):
        if any(a):
            yield "grid",[0,0,1,1],[0,1,0,1],np.array(a)*[1,0,0,1],np.array(a)*[0,1,1,0]
    rng = np.random.default_rng(seed)
    for i in range(count):
        n = int(rng.integers(2,18))
        x,y = rng.integers(1,n+1,2)
        row,col = rng.integers(x,size=n),rng.integers(y,size=n)
        a = rng.integers(0,11,size=(2,n)).astype(float)
        if i%3==0:
            a *= rng.uniform(.02,3.,size=(2,n))
        if i%4==0:
            a[rng.integers(2,size=n),np.arange(n)] = 0.
        if i%5==0:
            a[0,0] += a.sum()*1.3
        if not a.any():
            a[0,0] = 1.
        yield "random",row,col,a[0],a[1]


def check(count=400,seed=13410):
    rows = []
    grid = np.linspace(0.,1.,10001)
    for j,(name,r,c,g,b) in enumerate(instances(count,seed)):
        ans = bounds(r,c,g,b)
        a,d = direct(r,c,g,b)
        h,lo,hi = ans.good,ans.low.c,ans.high.c
        gap = max(abs(lo-a),abs(hi-d))
        opts = regret(h,lo,hi)
        def direct_regret(z):
            value = 0.
            for x in (a,d):
                u,v = max(0.,h-x),max(0.,1.-h-x)
                oracle = 2.*u*v/(u+2.*v) if u+v>0 else 0.
                value = np.maximum(value,u*(1.-z)**2+2.*v*z**2-oracle)
            return value
        # A maximum of quadratics can have a kink at its minimizer.
        # The uniform grid has a first-order error bound. Refine independently.
        excess = direct_regret(grid).min()-opts["regret"]
        left,right = 0.,1.
        for _ in range(90):
            mid1,mid2 = (2.*left+right)/3.,(left+2.*right)/3.
            if direct_regret(mid1)<direct_regret(mid2):
                right = mid2
            else:
                left = mid1
        error = max(abs(direct_regret((left+right)*.5)-opts["regret"]),
                    abs(direct_regret(opts["minimax"])-opts["regret"]))
        if (gap>3.e-8 or excess < -1.e-9 or excess>2.0001e-4 or error>1.e-9 or
                opts["regret"]>opts["independent_regret"]+1.e-10):
            raise ArithmeticError((name,j,ans,a,d,gap,excess,error))
        rows.append(dict(example=j,kind=name,n=len(g),reduced=ans.cells,h=h,lo=lo,hi=hi,
                         low_direct=a,high_direct=d,gap=gap,grid_error=excess,
                         search_error=error,cuts=ans.low.cuts+ans.high.cuts,
                         primal=max(ans.low.maximum_violation,ans.high.maximum_violation),**opts))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest",type=Path,default=Path("results/pair_checks"))
    parser.add_argument("--count",type=int,default=400)
    args = parser.parse_args()
    with threadpool_limits(1):
        frame = check(args.count)
    args.dest.mkdir(exist_ok=True,parents=True)
    frame.to_csv(args.dest/"bounds.csv",index=False,float_format="%.17g")
    print(frame.groupby("kind").agg(n=("n","size"),gap=("gap","max"),primal=("primal","max"),
                                   grid=("grid_error","max"),search=("search_error","max"),
                                   cuts=("cuts","sum")).to_string())
