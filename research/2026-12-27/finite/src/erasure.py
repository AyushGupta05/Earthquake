"""One exactly sufficient tagged file for a symmetric deletion model.

There is an unknown base permutation. k unknown rows always link to their
base partners. Each draw, including truth, independently links an exchangeable
subset of the other m-k rows to their base partners. The size law of this
subset is known. No other links are possible. This is a distinct release
from flagged_file: never interchange the two decoders.
"""
from fractions import Fraction
from math import comb

import numpy as np

from flagged import _send
from learning import _below, _fraction, _integer, _vector
from sampling import _samples


def erasure_file(left, right, draws, rng):
    """Release the observed union with a bit for seen but nonunanimous links."""
    a = np.asarray(draws)
    if a.ndim != 2:
        raise ValueError("need t x m integer matching samples")
    a = _samples(a[:, None, :], False)[:, 0, :]
    m = a.shape[1]
    if len(left) != m or len(right) != m:
        raise ValueError("lists and matching dimensions must agree")
    union = a.max(axis=0)
    unanimous = a.min(axis=0)
    seen = union >= 0
    if (len(set(union[seen])) != int(seen.sum())
            or any(np.any((row >= 0) & (row != union)) for row in a)):
        raise ValueError("draws conflict with a common base permutation")
    return _send(left, right, union, seen & (unanimous < 0), rng)


def _split(n, pos, take):
    """Unnormalized probabilities of drawing j positives without replacement."""
    return [(j, comb(pos, j)*comb(n-pos, take-j))
            for j in range(max(0, take+pos-n), min(take, pos)+1)]


def _optional(pmf, plus, minus):
    """Average likelihood for d=0,...,M positive optional products.

    For each d, coefficient r sums all products of r factors. Replace
    one minus by one plus using exact polynomial division in increasing
    degree. The recurrence uses O(M**2) rational operations overall.
    """
    m = len(pmf)-1
    weights = [p/comb(m, i) for i, p in enumerate(pmf)]
    coef = [comb(m, i)*minus**i for i in range(m+1)]
    values = []
    for d in range(m+1):
        values.append(sum(a*b for a, b in zip(coef, weights)))
        if d == m:
            break
        prev = coef[0]
        for i in range(1, m+1):
            new = coef[i]+plus*prev-minus*coef[i-1]
            prev, coef[i] = coef[i], new
    return values


def sign_likelihoods(file, k, eta, pmf):
    """Return the exact conditional likelihoods for -1 and +1 against fair signs.

    pmf[r] is the probability of r optional links. Use Fractions or integer
    weights summing to one. These likelihoods condition on the flag counts,
    under the uniform prior on the base permutation and protected subset.
    """
    m = len(file.left)
    flag = np.asarray(file.secondary)
    n = file.count
    if (not _integer(n) or not _integer(k) or not 0 <= int(k) <= int(n) <= m
            or flag.dtype.kind != 'b' or flag.shape != (int(n),) or not m):
        raise ValueError("invalid count, flags or number of protected links")
    n, k = int(n), int(k)
    u = n-int(flag.sum())
    p = tuple(_fraction(x) for x in pmf)
    e = _fraction(eta)
    if (u < k or not 0 <= e <= 1 or len(p) != m-k+1
            or sum(p) != 1 or min(p) < 0):
        raise ValueError("incompatible unanimity count, correlation or size law")
    x, y = _vector(file.left, m, True), _vector(file.right, m, True)
    agree = x[:n] == y[:n]
    a, h = int(agree[~flag].sum()), int(agree.sum())
    b, c = int((x[n:] == 1).sum()), int((y[n:] == 1).sum())
    z = m-n
    fixed = _split(u, a, k)
    unknown = _split(z, b, c)
    denominator = comb(u, k)*comb(z, c)

    def density(theta):
        plus, minus = 1+theta*e, 1-theta*e
        extra = _optional(p, plus, minus)
        total = Fraction(0)
        for j, count in fixed:
            links = plus**j * minus**(k-j)
            # l is the number of positive-positive pairs in a completion.
            total += count*links*sum(num*extra[h-j+z-b-c+2*l] for l, num in unknown)
        return total/denominator

    return density(-1), density(1)


def erasure_vote(file, k, eta, pmf, rng):
    """Balanced minimax sign decision for the model in this module."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    neg, pos = sign_likelihoods(file, k, eta, pmf)
    if neg == pos:
        return 2*_below(rng, 2)-1
    return 1 if pos > neg else -1
