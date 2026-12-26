"""P64. An exact test for single-use pair schedules and two parallel constructions."""
from itertools import combinations,permutations

import numpy as np


def layers(n,spec="split"):
    """Each layer is a matching, with zero-based indices in a total order."""
    if spec=="optimal":
        from experiments.optimal_depth import optimal
        return optimal(n)
    if n<1 or spec not in ("split","gap","xor"):
        raise ValueError("Unknown width or schedule")
    if n==1:
        return ()
    if spec=="gap":
        # Commute disjoint gates only. Each gate waits for its two predecessors.
        last = [-1]*n
        result = []
        for gap in range(n-1,0,-1):
            for i in range(n-gap):
                j = i+gap
                r = max(last[i],last[j])+1
                if r==len(result):
                    result.append([])
                result[r].append((i,j))
                last[i] = last[j] = r
        return tuple(map(tuple,result))
    if spec=="xor":
        by = {}
        for i,j in combinations(range(n),2):
            by.setdefault(i^j,[]).append((i,j))
        return tuple(tuple(by[t]) for t in sorted(by,reverse=True))
    left = n//2
    right = n-left
    outer = tuple(tuple((i,left+(i+t)%right) for i in range(left)) for t in range(right))
    a,b = layers(left),layers(right)
    shift = tuple(tuple((left+i,left+j) for i,j in q) for q in b)
    return outer+tuple((a[j] if j<len(a) else ())+q for j,q in enumerate(shift))


def times(n,schedule):
    if n<1:
        raise ValueError("Need at least one coordinate")
    t = np.full((n,n),-1,int)
    for r,block in enumerate(schedule):
        taken = set()
        for i,j in block:
            if (not 0<=i<j<n or i in taken or j in taken or t[i,j]>=0):
                raise ValueError("Each layer must be a matching of unused ordered pairs")
            taken.update((i,j))
            t[i,j] = r
    return t


def violation(n,schedule):
    """The return value is a missing pair or an invalid triple."""
    t = times(n,schedule)
    for i,j in combinations(range(n),2):
        if t[i,j]<0:
            return i,j
    for i,j,k in combinations(range(n),3):
        if t[i,k]>max(t[i,j],t[j,k]):
            return i,j,k
    return None


def adversary(n,schedule):
    """Construct binary inputs and copy decisions witnessing any failed criterion."""
    v = violation(n,schedule)
    if v is None:
        raise ValueError("No violation")
    x = np.zeros(n,int)
    if len(v)==2:
        i,k = v
        x[i] = 1
        keep = {i,k}
    else:
        i,j,k = v
        t = times(n,schedule)
        first = t[i,j]<t[j,k]
        x[[i,j]] = [1,int(not first)]
        keep = {i,j,k}
    before = x.copy()
    bits = {}
    for block in schedule:
        for a,b in block:
            if a in keep and b in keep:
                bit = int((a,b)==(i,j) or ((a,b)==(i,k) and first))
            else:
                bit = int(a in keep)
            bits[a,b] = bit
            if x[a]>x[b]:
                x[a] = x[b] = bit
    if np.all(x[:-1]<=x[1:]):
        raise ArithmeticError("Witness failed")
    return before,bits,x


def brute(n,order):
    """Binary rows as bit masks, keeping all reachable states under arbitrary gates."""
    rows = set(range(2**n))
    for i,j in order:
        a,b = 1<<i,1<<j
        after = set()
        for row in rows:
            if row&a and not row&b:
                after.update([row^a,row|b])
            else:
                after.add(row)
        rows = after
    return rows<={2**n-2**k for k in range(n+1)}


def exhaustive(n):
    if not 1<=n<=4:
        raise ValueError("Exhaustive enumeration grows factorially")
    count = valid = 0
    for order in permutations(combinations(range(n),2)):
        count += 1
        schedule = tuple((pair,) for pair in order)
        if brute(n,order)!=(violation(n,schedule) is None):
            raise ArithmeticError("Counterexample to schedule criterion")
        if violation(n,schedule) is None:
            valid += 1
        else:
            adversary(n,schedule)
    return count,valid
