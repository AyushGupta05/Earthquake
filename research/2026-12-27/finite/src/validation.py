"""Rank fixed binary classifiers using one full matching and one count.

Input uses 0/1. All candidates must have predictions in released row
order. H counts agreements of the first matching with an independent
second proposal. No identities or reference links are required. The
expectation identity for the raw difference needs exchangeable task
placement and calibrated draws. Counts do not diagnose either condition.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class Comparison:
    apparent: np.ndarray
    independent: np.ndarray
    scale: float
    score: np.ndarray
    estimated: np.ndarray

    def best(self):
        """Return every tied best index, using the study tolerance."""
        return np.flatnonzero(self.score >= self.score.max() - 1e-10)


def corrected(apparent, independent, scale):
    """Rank before clipping. Also return bounded descriptive estimates.

    Arrays may have leading dimensions for separate replications. Pass
    scale as a scalar or a column that broadcasts over the candidates.
    When scale is nonpositive use the independent-pair score as fallback.
    """
    a, b, r = np.broadcast_arrays(np.asarray(apparent, float),
                                  np.asarray(independent, float),
                                  np.asarray(scale, float))
    rank = np.where(r > 0, a - (1-r)*b, b)
    bounded = b + np.divide(a-b, r, out=np.zeros_like(a), where=r > 0)
    return rank, np.clip(bounded, 0, 1)


def _binary(x, ndim):
    a = np.asarray(x)
    if (a.ndim != ndim or not a.size or a.dtype.kind not in "biuf"
            or not np.all((a == 0) | (a == 1))):
        raise ValueError("nonempty numeric 0/1 arrays required")
    return a.astype(float, copy=False)


def compare(predictions, labels, agreements):
    """One shuffled full file, one integer H and any fixed candidate set.

    predictions has shape (candidates, rows), labels has shape (rows,).
    The scale is (H-1)/(m-1). A small or negative scale is a warning
    that the corrected estimates are unreliable. Positive scale alone
    does not certify that the ordering is correct.
    """
    a, y = _binary(predictions, 2), _binary(labels, 1)
    m = len(y)
    if m < 2 or a.shape[1] != m:
        raise ValueError("need a common length of at least two")
    if (not isinstance(agreements, Integral) or isinstance(agreements, bool)
            or not 0 <= int(agreements) <= m or int(agreements) == m-1):
        raise ValueError("impossible agreement count for two full matchings")
    r = (int(agreements)-1)/(m-1)
    observed = (a == y).mean(axis=1)
    p, q = a.mean(axis=1), y.mean()
    chance = p*q+(1-p)*(1-q)
    rank, estimate = corrected(observed, chance, r)
    return Comparison(observed, chance, r, rank, estimate)


def winning_scales(predictions, labels, candidate):
    """Where does this candidate exactly maximize the corrected score?

    Return rational endpoints, or None for an empty set. Intersect the
    closed interval with (0,1]. This is a sensitivity calculation holding
    the first file fixed. It ignores the simulation's numerical tie
    tolerance and is not a confidence interval for the link quality.
    """
    from fractions import Fraction
    a, y, j = _candidate(predictions, labels, candidate)
    m, p = len(y), int(y.sum())
    hits = [int(t) for t in (a == y).sum(axis=1)]
    # Integer counts, including the m**2 cross-pair denominator.
    pairs = [int(q)*p+(m-int(q))*(m-p) for q in a.sum(axis=1)]
    low, high = Fraction(0), Fraction(1)
    for h, count in zip(hits, pairs):
        slope = pairs[j]-count
        difference = m*(hits[j]-h)
        if slope > 0:
            low = max(low, 1-Fraction(difference, slope))
        elif slope < 0:
            high = min(high, 1-Fraction(difference, slope))
        elif difference < 0:
            return None
    return (low, high) if low <= high and high > 0 else None


def regret_bound(predictions, labels, agreements, candidate, *, variance, scale, delta=.05):
    """Conservative upper bound on a candidate's clean validation regret.

    Requires the theorem's uniform placement, iid proposals and independent
    truth of the same law, a pool fixed before placement, and conditional
    overlap mgf bounds V=variance, B=scale supplied from the design.
    Independent uniform block permutations allow variance equal to the
    number of nonsingleton blocks and scale=1. Do not infer these from H.
    Coverage 1-delta is joint over candidates, before seeing agreements.
    Output in [0,1]. No claim for later data or an arbitrary fitted linker.
    """
    from math import log, sqrt
    from numbers import Real
    a, y, j = _candidate(predictions, labels, candidate)
    if (any(isinstance(z, bool) or not isinstance(z, Real) or not np.isfinite(float(z))
            for z in (variance, scale, delta)) or variance < 0 or scale < 0 or not 0 < delta < 1):
        raise ValueError("need finite nonnegative V and B and delta in (0,1)")
    result = compare(a, y, agreements)
    if len(a) == 1:
        return 0.
    if result.scale <= 0:
        return 1.
    m = len(y)
    pr = float(y.mean())
    variation = pr*(1-pr)
    x = log(len(a)-1)-log(delta)
    # Worst case over the unknown true optimum. The deviation inequality
    # in the proof holds against that fixed optimum for all rivals at once.
    bound = 0.
    for i in range(len(a)):
        R = float(np.ptp(a[i]-a[j]))
        D = 2*variation*R
        v = R*R*(5*m*variation+3)/(m*m)+2*float(variance)*(D/(m-1))**2
        penalty = sqrt(2*x*v)+x*float(scale)*D/(3*(m-1))
        bound = max(bound, result.score[i]-result.score[j]+penalty)
    return min(1., float(bound)/result.scale)


def _candidate(predictions, labels, candidate):
    a, y = _binary(predictions, 2), _binary(labels, 1)
    if len(y) < 2 or a.shape[1] != len(y):
        raise ValueError("need a common length of at least two")
    if (not isinstance(candidate, Integral) or isinstance(candidate, bool)
            or not 0 <= int(candidate) < len(a)):
        raise ValueError("invalid candidate index")
    return a, y, int(candidate)
