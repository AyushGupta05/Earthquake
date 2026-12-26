"""Closed testing for a grid of actions with interval-shaped good sets.

Input is a batch of matrices of pointwise e-values. Requirement j is a row.
The tests need only marginal e-validity and interval-shaped population
success sets. The family and level must be fixed independently of these data.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np


def _scaled(evidence, level):
    e = np.asarray(evidence, dtype=float)
    if e.ndim != 3 or min(e.shape) == 0 or not np.isfinite(e).all() or np.any(e<0.):
        raise ValueError("Expected finite nonnegative trials by requirements by actions")
    if not 0.<level<1.:
        raise ValueError("Invalid error level")
    # Cap an individual contribution at the budget for the entire grid.
    return np.minimum(e*level,e.shape[-1]+1.)-1.


def _exact(matrix, level, structured):
    """Handle near-threshold tests with exact sums of the supplied floats."""
    alpha = Fraction(str(level))
    m = matrix.shape[-1]
    v = [[alpha*Fraction(float(z))-1 for z in row] for row in matrix]
    if not structured:
        small = [min(column) for column in zip(*v)]
        base = sum(min(x,0) for x in small)
        return [base+max(x,0)>=0 for x in small]

    def partial(values):
        result = [Fraction()]
        for x in values:
            result.append(result[-1]+x)
        return result

    left = list(map(min,zip(*(partial(row) for row in v))))
    right = list(map(min,zip(*(partial(reversed(row)) for row in v))))[::-1]
    first, end = 0, m
    best = right[m]
    for p in range(m,-1,-1):
        best = min(best,right[p])
        if left[p]+best < 0:
            first = p
            break
    best = left[0]
    for q in range(m+1):
        best = min(best,left[q])
        if right[q]+best < 0:
            end = q
            break
    return [first<=i<end for i in range(m)]


def close_interval(evidence, level=.05):
    """Reject all configurations containing a reported point in a failed ray.

    Linear runtime per matrix entry. p and q count positions, with p<=q.
    A configuration has bad indices [0,p) and [q,m), possibly empty.
    The left and right witnesses need not be the same requirement.
    """
    v = _scaled(evidence,level)
    n,_,m = v.shape
    zero = np.zeros((n,1))
    l = np.concatenate((zero, np.min(np.cumsum(v,axis=-1),axis=1)),axis=1)
    r = np.concatenate((np.min(np.cumsum(v[:,:,::-1],axis=-1),axis=1)[:,::-1],zero),axis=1)
    # Non-rejected prefix p if there is a q>=p with l[p]+r[q] nonpositive.
    left = l+np.minimum.accumulate(r[:,::-1],axis=-1)[:,::-1]
    right = r+np.minimum.accumulate(l,axis=-1)
    tol = 32.*m*m*np.finfo(float).eps
    uncertain = ((np.abs(left[:,1:])<=tol).any(axis=1) |
                 (np.abs(right[:,:-1])<=tol).any(axis=1))
    p_possible = left<0.
    q_possible = right<0.
    p_possible[:,0] = q_possible[:,-1] = True
    first = m - p_possible[:,::-1].argmax(axis=1)
    end = q_possible.argmax(axis=1)
    i = np.arange(m)
    approved = (i>=first[:,None]) & (i<end[:,None])
    for b in np.flatnonzero(uncertain):
        approved[b] = _exact(np.asarray(evidence)[b],level,True)
    return approved


def close_unstructured(evidence, level=.05):
    """Arithmetic e-closure over every subset, after pointwise intersection-union."""
    v = _scaled(evidence,level).min(axis=1)
    worst = np.minimum(v,0.).sum(axis=1,keepdims=True)+np.maximum(v,0.)
    approved = worst>=0.
    near = np.abs(worst)<=32.*v.shape[1]**2*np.finfo(float).eps
    for b in np.flatnonzero(near.any(axis=1)):
        approved[b] = _exact(np.asarray(evidence)[b],level,False)
    return approved


def fill_interval(mask):
    """Take the smallest interval containing the selected indices, including empty."""
    a = np.asarray(mask,dtype=bool)
    if a.ndim!=2 or min(a.shape)==0:
        raise ValueError("Expected trials by actions")
    return np.maximum.accumulate(a,axis=1) & np.maximum.accumulate(a[:,::-1],axis=1)[:,::-1]
