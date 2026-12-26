"""P87. Exact arithmetic for the one-threshold construction and many-threshold lower bound."""
from fractions import Fraction as F
from itertools import combinations


def law(threshold,menu,bottom,top):
    """A finite law with unique tilted medians for a monotone finite menu."""
    s,lo,hi = map(F,(threshold,bottom,top))
    items = sorted((F(p),F(x)) for p,x in menu)
    if not lo<s<=hi or not items or any(p<1 or not lo<=x<=hi for p,x in items):
        raise ValueError("Choose multipliers at least one and supported actions")
    if any(p>=q or x>y for (p,x),(q,y) in zip(items,items[1:])):
        raise ValueError("Require one nondecreasing action per distinct price")
    low = [p for p,x in items if x<s]
    high = [p for p,x in items if x>=s]
    switch = ((max(low)+min(high))/2 if low and high else
              (min(high)/2 if high else 2*max(low)))
    tail = 1/(1+switch)
    split = 1-tail
    out = {}
    for side,left,right,default in ((True,F(0),split,lo),(False,split,F(1),hi)):
        acts,levels = [],[]
        for p,x in items:
            if (x<s)==side:
                z = 1+(p-1)*tail
                levels.append(z/2 if side else 1-z/(2*p))
                acts.append(x)
        if not acts:
            acts = [default]
        cuts = [left]+[(u+v)/2 for u,v in zip(levels,levels[1:])]+[right]
        for x,l,r in zip(acts,cuts,cuts[1:]):
            out[x] = out.get(x,0)+r-l
    if sum(out.values())!=1 or min(out.values())<=0:
        raise ArithmeticError("Invalid atom masses")
    for p,x in items:
        if weighted_median(out,s,p)!=x:
            raise ArithmeticError("Wrong action")
    return out


def weighted_median(distribution,threshold,price):
    items = sorted((x,m*(price if x>=threshold else 1)) for x,m in distribution.items())
    remaining = sum(m for _,m in items)
    for x,m in items:
        remaining -= 2*m
        if remaining==0:
            raise ValueError("Median tie")
        if remaining<0:
            return x
    raise ArithmeticError("No median")


def construct(k,limit):
    """A two-input convex sublattice with a unique optimal response at each query."""
    cap = F(limit)
    if not isinstance(k,int) or k<1 or cap<=1:
        raise ValueError("Need a positive cutoff count and nontrivial cap")
    a = (1+cap)/2
    ratio = (a+1)/(a-1)
    thresholds = [F(i,k) for i in range(1,k+1)]
    gaps = [(cap-a)/(4*ratio)**r for r in range(k,0,-1)]
    b = [a+g for g in gaps]
    c = [a+2*ratio*g for g in gaps]
    # One segment per gap, then the final segment up to one.
    slopes = [2/(l+r) for l,r in zip([a]+c,b+[cap])]
    knots = [F(0)]+[F(2*j-1,2*k) for j in range(1,k+1)]+[F(1)]
    heights = [F(1)]
    for l,r,m in reversed(list(zip(knots,knots[1:],slopes))):
        heights.append(heights[-1]-m*(r-l))
    heights.reverse()
    if any(x>y or y>1 for x,y in zip(knots,heights)):
        raise ArithmeticError("Lost a constant")
    if any(not (0<v<u<1) for u,v in zip(slopes,slopes[1:])):
        raise ArithmeticError("Curve not increasing and concave")
    choices = {}
    for p in [F(1),a]+b+c:
        gain = [p*y-x for x,y in zip(knots,heights)]
        if gain.count(max(gain))!=1:
            raise ArithmeticError("Nonunique optimizer")
        choices[p] = knots[gain.index(max(gain))]
    if choices[a]!=0:
        raise ArithmeticError("Wrong starting response")
    for j in range(k):
        if not a<b[j]<c[j]<cap or not choices[b[j]]==choices[c[j]]==knots[j+1]:
            raise ArithmeticError("Inconsistent price response")
    for i,j in combinations(range(k),2):
        if (a-1)*(c[j]+1)<=(a+1)*(b[j]-1):
            raise ArithmeticError("Insufficient price separation")
        deficit = min(thresholds[i]-choices[a],choices[b[j]]-thresholds[i],
                      thresholds[j]-choices[c[j]])
        if deficit<F(1,2*k):
            raise ArithmeticError("Insufficient response separation")
    return thresholds,a,b,c,choices
