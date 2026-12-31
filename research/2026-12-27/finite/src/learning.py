"""Posterior draws for the two learning problems, one block at a time.

Each row of 'draws' is an independent partial matching. Truth is an
independent draw from the same law. Use -1 for a missing right endpoint.
At least ceil(m/2) links must be certain in the law. Checking the supplied
sample can refute this promise but cannot establish it.

The vote and hard selection use integer randomization. Nonlinear weights
are rounded down at each step on a grid of spacing 1/(384*t*m**3). See
the paper for its additive error bound. The ideal unrounded coefficients
are available in exact_learning.weights for small mathematical examples.
"""
from collections import Counter
from fractions import Fraction
from math import isqrt

import numpy as np

from directional import _release
from sampling import _samples


def _integer(n):
    return type(n) is int or (isinstance(n, np.integer) and n.dtype.kind in "iu")


def integer_weights(t, m, *, method="nonlinear"):
    """Return positive denominator H and integer numerators for 0 through t hits."""
    if not (_integer(t) and _integer(m) and t > 0 and m > 0):
        raise ValueError("positive integer t,m required")
    t, m = int(t), int(m)
    if method == "raw":
        return t, tuple(range(t+1))
    if method == "majority":
        return 1, tuple(int(2*j > t) for j in range(t+1))
    if method == "unanimous":
        return 1, (0,)*t + (1,)
    if method != "nonlinear":
        raise ValueError("unknown method")
    h = 384*t*m**3
    w = [0]*(t+1)
    w[t] = h
    for j in range(t-1, 0, -1):
        w[j] = (t-j)*w[j+1]**2//((j+1)*h)
        if w[j] == 0:
            break
    return h, tuple(w)


def _counts(draws):
    s = np.asarray(draws)
    if s.ndim != 2:
        raise ValueError("need t x m integer posterior draws for one block")
    s = _samples(s[:, None, :], False)[:, 0, :]
    t, m = s.shape
    freq = Counter((int(i), int(row[i])) for row in s for i in np.flatnonzero(row >= 0))
    if sum(n == t for n in freq.values()) < (m+1)//2:
        raise ValueError("transcript contradicts the assumed number of certain links")
    return t, m, freq


def _weights(draws, method):
    t, m, freq = _counts(draws)
    h, w = integer_weights(t, m, method=method)
    return m, h, ((i, j, w[n]) for (i, j), n in freq.items() if w[n])


def _vector(x, m, signs):
    x = np.asarray(x)
    if (x.shape != (m,) or x.dtype.kind not in 'fiu'
            or not np.all(np.isfinite(x))
            or (signs and not np.all((x == 1) | (x == -1)))):
        raise ValueError("need one finite real value per slot, +/-1 for voting")
    return x


def _below(rng, high):
    """Uniform arbitrary-width integer in range(high) by rejection sampling."""
    n = (high-1).bit_length()
    if n == 0:
        return 0
    while True:
        j = int.from_bytes(rng.bytes((n+7)//8), "big") & ((1 << n)-1)
        if j < high:
            return j


def vote(left, right, draws, rng, *, method="nonlinear"):
    """Predict +/-1 using both original sign lists and all sampled matchings."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    m, h, cells = _weights(draws, method)
    x, y = _vector(left, m, True), _vector(right, m, True)
    total = sum(w*int(x[i])*int(y[j]) for i, j, w in cells)
    return 1 if _below(rng, 2*h) < h+total else -1


def _fraction(a):
    # An existing Fraction can retain a fixed-width NumPy numerator.
    if isinstance(a, np.floating):
        return Fraction(*map(int, a.as_integer_ratio()))
    r = Fraction(a.item() if isinstance(a, np.generic) else a)
    return Fraction(int(r.numerator), int(r.denominator))


def responses(centered, draws, *, method="nonlinear", rational=False):
    """Predict right responses from known centered means g(X_i), never test labels.

    No regression is fitted. rational=True returns exact Fractions for the
    quantized rule on rational inputs. The default sums weighted binary64
    inputs exactly before rounding each output once to binary64.
    """
    m, h, cells = _weights(draws, method)
    if rational:
        x = tuple(_fraction(a) for a in centered)
        if len(x) != m:
            raise ValueError("need one centered mean per left slot")
        out = [Fraction(0)]*m
        for i, j, w in cells:
            out[j] += w*x[i]/h
        return tuple(out)
    x = _vector(centered, m, False)
    if x.dtype.kind == "f" and x.dtype.itemsize > 8:
        if (np.abs(x) > np.finfo(float).max).any():
            raise ValueError("mean outside binary64 range, use rational=True")
    # Binary64 denominators are powers of two. Accumulate a common
    # denominator per output to avoid both underflow and overflow.
    totals = [0]*m
    den = [1]*m
    for i, j, w in cells:
        num, div = float(x[i]).as_integer_ratio()
        if div > den[j]:
            totals[j] *= div // den[j]
            den[j] = div
        totals[j] += num*w*(den[j] // div)
    return np.array([v/(h*d) for v, d in zip(totals, den)])


def _threshold(t, rng):
    """Threshold for the variable-size sign rule. All draws count at small t."""
    if t < 16:
        return t
    # First flip t fair bits. Early return keeps the expected overhead constant.
    for _ in range(t):
        if _below(rng, 2):
            return t
    # Use probability 1/ceil(sqrt(t)) instead of 1/sqrt(t), within factor two.
    if _below(rng, isqrt(t-1)+1):
        return t
    last = (t.bit_length()-1)//2 - 2
    ticket = _below(rng, (16**(last+1)-1)//15)
    for j in range(last+1):
        mass = 16**(last-j)
        if ticket < mass:
            # Smallest r with (2r-t) * 2**j >= 2 sqrt(t).
            excess = (isqrt(4*t-1) >> j)+1
            return (t+excess+1)//2
        ticket -= mass
    raise ArithmeticError("unreachable threshold")


def hard_file(left, right, draws, rng, *, rule="variable"):
    """Publish a shuffled File with k pairs, all unanimous, or random threshold.

    Use the sign of the sum of prefix products and an independent fair coin
    at zero. Keep the random generator and all routing private.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    if rule not in ("fixed", "unanimous", "variable"):
        raise ValueError("unknown hard selection rule")
    t, m, freq = _counts(draws)
    if len(left) != m or len(right) != m:
        raise ValueError("lists and matching dimensions must agree")
    cutoff = _threshold(t, rng) if rule == "variable" else t
    pairs = [edge for edge, n in freq.items() if n >= cutoff]
    if rule == "fixed":
        pairs = pairs[:(m+1)//2]
    x, y = zip(*pairs)
    return _release(left, right, x, y, rng)
