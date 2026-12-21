"""P76. Exact integer witnesses and within-class order repair on finite grids."""
from dataclasses import dataclass
from itertools import combinations
from math import lcm


def domain(rows):
    C = tuple(sorted(set(tuple(v) for v in rows)))
    if not C or not C[0] or any(len(x)!=len(C[0]) or any(type(y) is not int for y in x) for x in C):
        raise ValueError("Specify a nonempty set of equally long integer vectors")
    return C


def below(a,b):
    return all(x<=y for x,y in zip(a,b))


def meet(a,b):
    return tuple(map(min,a,b))


def join(a,b):
    return tuple(map(max,a,b))


def constant_path(C):
    """Levels are encoded at six times their true value to avoid rounding."""
    levels = [sorted(set(x)) for x in zip(*C)]
    breaks = {3*(a+b) for grid in levels for a,b in zip(grid,grid[1:])}
    if not breaks:
        return [(C[0],0,1)]
    knots = [min(breaks)-3,*sorted(breaks),max(breaks)+3]
    out = []
    for a,b in zip(knots,knots[1:]):
        # Both levels are strictly between consecutive global switch points.
        v = tuple(min(grid,key=lambda x:abs(6*x-(a+1))) for grid in levels)
        out.append((v,a+1,b-1))
    return out


@dataclass(frozen=True)
class Law:
    # Each observation is (coordinate, label times six, unnormalized mass).
    observations: tuple
    prices: tuple   # ordered triples (label times six, price one, price two)

    def risks(self,C):
        v = {s:(p,q) for s,p,q in self.prices}
        if (not v or len(self.prices)!=len(v) or tuple(sorted(v))!=tuple(v)
                or not self.observations or any(min(pair)<=0 for pair in v.values())
                or any(q*b>p*c for (_,p,q),(_,b,c) in zip(self.prices,self.prices[1:]))
                or any(not 0<=i<len(C[0]) or y not in v or w<=0 for i,y,w in self.observations)):
            raise ValueError("Inconsistent law or decreasing price ratio")
        return tuple({x:sum(m*v[y][k]*abs(6*x[i]-y) for i,y,m in self.observations)
                      for x in C} for k in range(2))

    def optima(self,C):
        def best(cost):
            optimum = min(cost.values())
            return [x for x in C if cost[x]==optimum]
        return tuple(best(v) for v in self.risks(C))

    def fails(self,C):
        left,right = self.optima(C)
        return all(not below(a,b) for a in left for b in right)


def lattice_obstruction(C):
    cells = set(C)
    for a,b in combinations(C,2):
        if meet(a,b) not in cells:
            return a,b,1
        if join(a,b) not in cells:
            return a,b,-1
    return None


def corner_law(C,a,b,sign):
    """Expose a missing meet, reflecting both loss and prices for a missing join."""
    if (sign not in (-1,1) or a not in C or b not in C
            or (meet(a,b) if sign==1 else join(a,b)) in C):
        raise ValueError("Specify two rules with a missing corner")
    def flip(x):
        return tuple(sign*t for t in x)
    a,b = flip(a),flip(b)
    low,high = meet(a,b),join(a,b)
    K = [flip(x) for x in C if below(low,flip(x)) and below(flip(x),high)]
    width = 1+max(y-x for x,y in zip(low,high))
    alpha = [2*width**k for k in range(len(a))]
    x = min(K,key=lambda z:sum(i*j for i,j in zip(z,alpha)))
    target = b if below(x,a) else a
    yvals = sorted(set((*low,*high)))
    height = {v:i+1 for i,v in enumerate(yvals)}
    common = lcm(*(height[v]-height[u] for u,v in zip(low,high) if v>u))
    w = [0 if u==v else 2*(alpha[i]-(1 if target[i]==u else -1))*common//(height[v]-height[u])
         for i,(u,v) in enumerate(zip(low,high))]
    M = 1+max(common*alpha[i]//wi for i,wi in enumerate(w) if wi)
    while True:
        obs = []
        for i,(u,v) in enumerate(zip(low,high)):
            if u==v:
                obs.append((i,6*sign*u,2*M*common))
            else:
                obs.extend(((i,6*sign*u,M*w[i]+common*alpha[i]),
                            (i,6*sign*v,M*w[i]-common*alpha[i])))
        prices = [(6*sign*s,1,M+height[s]) if sign==1 else (6*sign*s,M+height[s],1)
                  for s in yvals]
        law = Law(tuple(obs),tuple(sorted(prices)))
        if law.fails(C):
            return law
        M *= 2


def constant_law(C,c,s,t):
    if (c in C or (c,s,t) not in constant_path(C) or lattice_obstruction(C) is not None):
        raise ValueError("Specify a missing nearest vector in a sublattice")
    i,j = next((i,j) for i,x in enumerate(c) for j,y in enumerate(c)
               if not any(v[i]>=x and v[j]<=y for v in C))
    M = 2
    while True:
        law = Law(((i,s,M),(j,t,1)),((s,1,1),(t,1,M*M)))
        if law.fails(C):
            return law
        M *= 2


def classify(rows):
    """Return 'valid' or the first failed condition and a certified adverse law."""
    C = domain(rows)
    miss = lattice_obstruction(C)
    if miss is not None:
        a,b,sign = miss
        return ("meet" if sign==1 else "join"),corner_law(C,a,b,sign)
    for c,s,t in constant_path(C):
        if c not in C:
            return "constant",constant_law(C,c,s,t)
    return "valid",None


def repair(C,a,b,law):
    """Apply the shared projected level minimizing risk under the first price."""
    C = domain(C)
    if a not in C or b not in C:
        raise ValueError("Unknown supplied forecasts")
    path = constant_path(C)
    if lattice_obstruction(C) is not None or any(c not in C for c,_,_ in path):
        raise ValueError("The class does not admit universal repair")
    p,q = law.risks(C)
    choices = [(meet(a,join(b,c)),join(b,meet(a,c))) for c,_,_ in path]
    x,y = min(choices,key=lambda xy:p[xy[0]])
    if not below(x,y) or p[x]>p[a] or q[y]>q[b]:
        raise ArithmeticError("Invalid comparison")
    return x,y
