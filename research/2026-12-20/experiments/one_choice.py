"""Bicriteria routing. One discrete option per context, no neural mixing across options."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import heapq

import numpy as np

from experiments.lattice import lower,Point,SCALE


@dataclass
class Bound:
    product: int
    decision: tuple
    upper: Fraction
    split: tuple
    rate: Fraction
    quadratic: Fraction


def relax(hulls):
    """Add local polygons without a Cartesian product, retaining collinear ties."""
    decision = [p[0].rule for p in hulls]
    a = -sum(p[0].mean for p in hulls)
    b = -sum(p[0].high for p in hulls)
    edges = []
    for k,points in enumerate(hulls):
        for x,y in zip(points,points[1:]):
            u,v = y.mean-x.mean,x.high-y.high
            if u<=0 or v<=0:
                raise ArithmeticError("Not a decreasing boundary")
            edges.append((Fraction(-v,u),k,x.rule,y.rule,u,v))
    best = a*b if a>0 and b>0 else 0
    plan = tuple(decision) if best else ()
    upper,where,rate,gap = Fraction(best),(),Fraction(0),Fraction(0)
    for _,k,left,right,u,v in sorted(edges):
        if decision[k]!=left:
            raise ArithmeticError("Incorrect hull order")
        jump = a*v-b*u
        axis = a*v+b*u
        if 0<jump<2*u*v and axis>0:
            # The product is (a-su)(b+sv). Evaluate its interior optimum.
            top = Fraction(axis**2,4*u*v)
            if top>upper:
                where,rate,upper = (k,left,right),Fraction(jump,2*u*v),top
                gap = u*v*min(rate,1-rate)**2
        a,b = a-u,b+v
        decision[k] = right
        if a>0 and b>0 and a*b>best:
            best,plan = a*b,tuple(decision)
        if best>=upper:
            upper,where,rate,gap = Fraction(best),(),Fraction(0),Fraction(0)
    if upper-best>gap:
        raise ArithmeticError("Quadratic integrality bound violated")
    return Bound(best,plan,upper,where,rate,gap)


@dataclass
class Routing:
    options: np.ndarray
    product: int
    upper: Fraction
    root: Bound
    nodes: int

    def summary(self):
        return dict(value=self.product/SCALE**2,upper=float(self.upper/SCALE**2),
                rounded=self.root.product/SCALE**2,root=float(self.root.upper/SCALE**2),
                fraction=float(self.root.rate),quadratic=float(self.root.quadratic/SCALE**2),
                fractional=bool(self.root.split),closed=self.upper==self.product,nodes=self.nodes)


def solve(cost,limit=101,tolerance=1.e-5,global_fallback=False):
    a = np.asarray(cost)
    if (a.ndim!=3 or a.shape[-1]!=2 or not a.size or not np.issubdtype(a.dtype,np.integer)
            or not isinstance(limit,int) or limit<1 or not 0.<=tolerance<=1.):
        raise ValueError("Require discrete cost pairs per leaf and decision")
    g,d,_ = a.shape
    if not global_fallback and (a[:,0]!=0).any():
        raise ValueError("The first option must be the zero-cost reference")
    @lru_cache(maxsize=2048)
    def hull(i,options):
        return lower(Point(int(a[i,j,0]),int(a[i,j,1]),j) for j in options)
    def query(sets):
        return relax([hull(i,s) for i,s in enumerate(sets)])
    initial = (tuple(range(d)),)*g
    root = query(initial)
    nodes = 1
    best = root.product
    plan = root.decision if best else ((-1 if global_fallback else 0),)*g
    pending = [(-root.upper,0,initial,root.split)] if root.upper>best else []
    gap = Fraction(str(tolerance))
    while pending and nodes+2<=limit:
        top = -pending[0][0]
        if top-best<=gap*top:
            break
        _,_,parent,(i,left,right) = heapq.heappop(pending)
        if left not in parent[i] or right not in parent[i]:
            raise ArithmeticError("Invalid branching options")
        for options in ((left,),tuple(j for j in parent[i] if j!=left)):
            child = parent[:i]+(options,)+parent[i+1:]
            report = query(child)
            nodes += 1
            if report.upper>top:
                raise ArithmeticError("Child relaxation above parent")
            if report.product>best:
                best,plan = report.product,report.decision
            if report.upper>best:
                heapq.heappush(pending,(-report.upper,nodes,child,report.split))
    bound = max(Fraction(best),-pending[0][0]) if pending else Fraction(best)
    impl = [0,0] if min(plan)<0 else [-sum(int(a[i,j,h]) for i,j in enumerate(plan)) for h in range(2)]
    if min(impl)<0 or impl[0]*impl[1]!=best:
        raise ArithmeticError("Infeasible integral incumbent")
    return Routing(np.array(plan),best,bound,root,nodes)


def rounded(delta):
    a = np.asarray(delta,float)
    if not a.size or not np.isfinite(a).all() or abs(a).max()*SCALE>2.**62:
        raise ValueError("Invalid fixed-point costs")
    return np.rint(a*SCALE).astype(np.int64)
