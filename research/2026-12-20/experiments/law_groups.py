"""P87. Minimum number of distributions per input under cutoff-specific routing."""
from functools import lru_cache

import numpy as np

from experiments.menu_law import EPS,reduced,ranks


def cover(n,valid):
    """Small exact set partition. Memoize subproblems and prune at two."""
    if not isinstance(n,int) or not 1<=n<=16:
        raise ValueError("Choose up to 16 cutoffs")
    ok = lru_cache(None)(valid)
    universe = (1<<n)-1
    if ok(universe):
        return 1
    if any(not ok(1<<j) for j in range(n)):
        return -1

    @lru_cache(None)
    def best(mask):
        if ok(mask):
            return 1
        # Try separating a suffix. This includes a lone uppermost threshold.
        top = 1<<(mask.bit_length()-1)
        for j in range(mask.bit_length()-1,0,-1):
            right = mask&((1<<j)-1)
            if right and ok(mask^right) and ok(right):
                return 2
        bound = mask.bit_count()
        rest = mask^top
        extra = rest
        while True:
            left = top|extra
            if left!=mask and ok(left):
                bound = min(bound,1+best(mask^left))
                if bound<=2:
                    break
            if not extra:
                break
            extra = (extra-1)&rest
        return bound

    return best(universe)


def minimum(lo,hi,prices):
    low,high = np.asarray(lo,float),np.asarray(hi,float)
    costs = np.asarray(prices,float)
    if costs.ndim!=2 or costs.shape!=(len(low),2) or high.shape!=low.shape:
        raise ValueError("Inconsistent menu")
    cuts = np.unique(costs[costs[:,1]>1.,0])
    masks = np.zeros(len(costs),np.int64)
    for j,s in enumerate(cuts):
        masks[(costs[:,0]==s)&(costs[:,1]>1.)] = 1<<j
    def valid(subset):
        ix = (masks==0)|((masks&subset)>0)
        return reduced(low[ix],high[ix],costs[ix])>=-EPS
    return cover(len(cuts),valid) if len(cuts) else (1 if valid(0) else -1)


class Counter:
    def __init__(self,price):
        self.price = np.array(price,float)
        if self.price.ndim!=2 or self.price.shape[1]!=2:
            raise ValueError("Price matrix required")
        self.seen = {}

    def count(self,lo,hi):
        if (lo.ndim!=2 or lo.shape!=hi.shape or lo.shape[1]!=len(self.price)
                or np.any(lo>hi) or not len(lo)):
            raise ValueError("Need a nonempty collection of ordered intervals")
        s = np.broadcast_to(self.price[:,0],lo.shape)
        order = np.ascontiguousarray(ranks(np.c_[lo,hi,s]))
        rows = order.view(np.dtype((np.void,order.shape[1]))).ravel()
        values,ix,inverse = np.unique(rows,return_index=True,return_inverse=True)
        k = np.empty(len(ix),np.int32)
        for i,(key,j) in enumerate(zip(values,ix)):
            token = key.tobytes()
            if token not in self.seen:
                self.seen[token] = minimum(lo[j],hi[j],self.price)
            k[i] = self.seen[token]
        return k[inverse.reshape(-1)]

    def evaluate(self,acts):
        acts = np.asarray(acts,float)
        parts = []
        for p in range(0,len(acts),16384):
            a = acts[p:p+16384]
            parts.append(np.column_stack((self.count(a,a),self.count(a-.01,a+.01))))
        result = np.concatenate(parts)
        order = np.where(result<0,np.inf,result)
        if (order[:,1]>order[:,0]).any():
            raise ArithmeticError("Relaxing an interval increased the minimum")
        return result
