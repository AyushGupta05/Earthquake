"""P134. Sharp agreement bounds for evidence with two overlapping groupings.

x[0,e] and x[1,e] allocate mass of each color to mixed pairs. The two
mixed marginals have total c. The probability of agreement in color j is
its original marginal minus c. The LP has no variable for a pair of edges.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

TOL = 2.e-8


def axis(labels, p):
    """Compress a dominant category to a wildcard and merge its complement."""
    a = np.asarray(labels)
    if a.shape!=p.shape or a.dtype.kind not in "iuUS":
        raise ValueError("Expected one integer or text group per edge")
    _, ix = np.unique(a,return_inverse=True)
    w = np.bincount(ix,weights=p)
    k = w.argmax()
    return np.where(ix==k,-1,0) if w[k]>.5 else ix


def compress(labels, p):
    """A negative row or column can coincide with itself in a pair."""
    p = np.asarray(p,float)
    if (p.ndim!=2 or p.shape[0]!=2 or not np.isfinite(p).all() or
            (p<0.).any() or not np.isfinite(p.sum()) or p.sum()<=0. or len(labels)!=2):
        raise ValueError("Expected positive total mass on two colored edge lists")
    p = p/p.sum()
    a,b = (axis(g,p.sum(0)) for g in labels)
    occupied = p.sum(0)>0
    cells, which = np.unique(np.column_stack((a,b))[occupied],axis=0,return_inverse=True)
    mass = np.array([np.bincount(which,weights=x[occupied]) for x in p])
    return cells,mass


def rectangles(cells, residual, c, tol=1.e-9):
    """Linear separation, given the singleton inequalities.

    A violated four-corner inequality has a term greater than c/4.
    Each marginal has mass c. At most three terms in each can qualify.
    """
    lookup = {tuple(e):i for i,e in enumerate(cells)}
    index = np.flatnonzero((cells>=0).all(1))
    cuts = set()
    for color in (0,1):
        a,b = residual[color],residual[1-color]
        for u in index[a[index] > .25*c]:
            i,j = cells[u]
            for v in index:
                k,l = cells[v]
                if i==k or j==l or a[v]<=0.:
                    continue
                f = lookup.get((i,l))
                g = lookup.get((k,j))
                if f is None or g is None:
                    continue
                if a[u]+a[v]+b[f]+b[g] > c+tol:
                    left,right = sorted([int(u),int(v)]),sorted([f,g])
                    cuts.add(tuple(left+right if color==0 else right+left))
    return sorted(cuts)


class Linear:
    """Build sparse inequalities with explicit variables for vertex totals."""
    def __init__(self,n):
        self.n = n
        self.row,self.col,self.val,self.bound = [],[],[],[]

    def add(self,terms,rhs=0.):
        for j,x in terms:
            self.row.append(len(self.bound))
            self.col.append(j)
            self.val.append(x)
        self.bound.append(rhs)

    def system(self):
        return (coo_matrix((self.val,(self.row,self.col)),
                           shape=(len(self.bound),self.n)).tocsr(),
                np.asarray(self.bound,float))


@dataclass
class Endpoint:
    c: float
    cuts: int
    rounds: int
    maximum_violation: float


def optimize(cells, p, maximize):
    n = len(cells)
    ptotal = p.sum(1)
    nodes = {}
    incident = [[] for _ in range(n)]
    for e, pair in enumerate(cells):
        for axis_id,value in enumerate(pair):
            if value>=0:
                v = (axis_id,int(value))
                nodes.setdefault(v,[]).append(e)
                incident[e].append(v)
    nv = len(nodes)
    vertices = {v:i for i,v in enumerate(nodes)}
    def at(j,v):
        return 2*n+j*nv+vertices[v]
    last = 2*(n+nv)
    eq, le = Linear(last+1),Linear(last+1)
    for j in range(2):
        eq.add([(j*n+i,1) for i in range(n)]+[(last,-1)])
        for v,indices in nodes.items():
            eq.add([(j*n+i,1) for i in indices]+[(at(j,v),-1)])
            # Remaining same-color mass at the vertex <= half that color's total.
            le.add([(last,1),(at(j,v),-2)],ptotal[j]-2*p[j,indices].sum())
        for e,adj in enumerate(incident):
            # Singleton against its entire row and column in the other marginal.
            terms = [(j*n+e,1),(last,-1)]+[(at(1-j,v),1) for v in adj]
            if len(adj)==2:
                terms.append(((1-j)*n+e,-1))
            le.add(terms)
    for v in nodes:
        le.add([(at(0,v),1),(at(1,v),1),(last,-1)])
    cap = np.r_[p.ravel(),np.ones(2*nv),ptotal.min()]
    cost = np.zeros(last+1)
    cost[-1] = -1. if maximize else 1.
    aeq,beq = eq.system()
    seen = set()
    iteration = 0
    while True:
        iteration += 1
        aub,bub = le.system()
        result = linprog(cost,A_ub=aub,b_ub=bub,A_eq=aeq,b_eq=beq,
                         bounds=np.column_stack((np.zeros_like(cap),cap)),method="highs",
                         options=dict(primal_feasibility_tolerance=1.e-10,
                                      dual_feasibility_tolerance=1.e-10))
        if not result.success:
            raise ArithmeticError(result.message)
        x = result.x
        c = float(np.clip(x[-1],0.,ptotal.min()))
        worst = float(max(0., np.abs(aeq@x-beq).max(),(aub@x-bub).max(),-x.min(),(x-cap).max()))
        if worst>TOL or not np.isfinite(x).all():
            raise ArithmeticError("LP feasibility lost")
        residual = np.maximum(0.,x[:2*n].reshape(2,n))
        more = rectangles(cells,residual,c)
        if not more:
            return Endpoint(c,len(seen),iteration,worst)
        for cut in more:
            if cut in seen:
                raise ArithmeticError("A rectangle constraint remains violated")
            a,b,d,e = cut
            le.add([(a,1),(b,1),(n+d,1),(n+e,1),(last,-1)])
            seen.add(cut)


@dataclass
class Bounds:
    good: float
    low: Endpoint
    high: Endpoint
    cells: int


def bounds(row, col, good, bad):
    cells,p = compress((row,col),np.asarray([good,bad],float))
    lo,hi = [optimize(cells,p,d) for d in (False,True)]
    if lo.c>hi.c+TOL:
        raise ArithmeticError("Reversed agreement interval")
    if lo.c>hi.c:
        lo.c = hi.c = .5*(lo.c+hi.c)
    return Bounds(float(np.clip(p[0].sum(),0.,1.)),lo,hi,len(cells))


def regret(h, lo, hi, penalty=2.):
    """Worst regret and its minimizer over the interval of mixed mass."""
    if (not np.isfinite([h,lo,hi,penalty]).all() or penalty<=0. or
            not 0.<=h<=1. or not 0.<=lo<=hi<=min(h,1.-h)+TOL):
        raise ValueError("Invalid marginal probability, bracket or penalty")
    c = np.minimum(np.array([lo,hi]),min(h,1.-h))
    a = np.maximum(h-c,0.)
    b = np.maximum((1.-h)-c,0.)
    weights = a+penalty*b
    if weights[0]<=1.e-14:
        # Neither endpoint assigns effective agreement mass.
        return dict(minimax=1./(1.+penalty),worst_loss=1./(1.+penalty),
                    low_opt=0.,high_opt=1.,regret=0.,independent_regret=0.)
    opt = np.divide(a,weights,out=np.zeros(2),where=weights>1.e-14)
    if weights[1]<=1.e-14:
        opt[1] = opt[0]
    value = np.average(opt,weights=np.sqrt(weights))
    iid = h*h/(h*h+penalty*(1.-h)**2)
    def cost(g):
        return float(np.max(weights*(g-opt)**2))
    return dict(minimax=float(value),worst_loss=float(opt[0]),low_opt=float(opt.min()),
                high_opt=float(opt.max()),regret=cost(value),independent_regret=cost(iid))
