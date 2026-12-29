"""Model selection with two fixed classifiers, Appendix N.

The analyst sees paired and unused values. Inputs are precomputed
predictions on the released feature list, in its released order.
+1 chooses the first classifier and -1 the second. No predictor is fit.
"""
from dataclasses import replace
from fractions import Fraction
from math import isqrt

import numpy as np

from few import agreement_vote
from learning import _below, _integer, _vector


def disagreement(plus, minus, rng):
    """Keep the first prediction on disagreement; independently randomize ties."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    m = len(plus)
    a = _vector(plus, m, True).astype(np.int8)
    b = _vector(minus, m, True).astype(np.int8)
    ties = a == b
    a[ties] = 2*rng.integers(0, 2, size=int(ties.sum()), dtype=np.int8)-1
    return a


def _score(left, right, n):
    """Integer numerator and denominator including the correction for imbalance."""
    m = len(left)
    raw = sum(int(a)*int(b) for a, b in zip(left[:n], right[:n]))
    if 4*n > 3*m:
        return raw, 1
    p = m//8
    estimate = sum(map(int, right[:p]))
    difference = sum(map(int, left[p:2*p]))-sum(map(int, left[n:n+p]))
    return 4*p*raw-estimate*difference, 4*p


def choose(file, plus, minus, rng):
    """Use an unflagged file of all unanimous pairs; no balance promise needed.

    file.left contains the features, file.right their candidate labels.
    plus and minus are +/-1 predictions from classifiers fixed before validation.
    The provider should use hard_file(..., rule="unanimous").
    """
    if hasattr(file, "secondary"):
        raise ValueError("choose needs a plain unanimous file, not an agreement file")
    m, n = len(file.left), file.count
    if m < 8 or not _integer(n) or not (m+1)//2 <= n <= m:
        raise ValueError("need m >= 8 and a majority of unanimous pairs")
    if len(plus) != m:
        raise ValueError("predictions must follow every released feature")
    b = _vector(file.right, m, True)
    a = disagreement(plus, minus, rng)
    if _below(rng, 2):
        a, b = b, a
    s, d = _score(a, b, int(n))
    return 1 if _below(rng, 2*d) < d+s else -1


def choose_agreement(file, plus, minus, t, rng):
    """Balanced margin. Use an agreement_file and its public number of draws.

    The finite comparison uses t=2. This decodes the literal agreement mark,
    not the level code of flagged_file. Randomize ties only after the release.
    """
    if not hasattr(file, "secondary"):
        raise ValueError("agreement marks are required")
    if len(plus) != len(file.left):
        raise ValueError("predictions must follow every released feature")
    signs = disagreement(plus, minus, rng)
    return agreement_vote(replace(file, left=signs), t, rng)


def choose_nested(file, plus, minus, rng):
    """Balanced labels. Use the entire first assignment as a plain file.

    Assumes plus >= minus everywhere. Fit neither classifier to these lists.
    For the reverse inclusion exchange their names and negate the decision.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    m, n = len(file.left), file.count
    if (hasattr(file, "secondary") or m < 2 or not _integer(n)
            or not (m+1)//2 <= n <= m):
        raise ValueError("need a plain file of the first assignment")
    a, b = _vector(plus, m, True), _vector(minus, m, True)
    y = _vector(file.right, m, True)
    if np.any(a < b):
        raise ValueError("the first positive set must contain the second")
    score = sum(int(v) if u != w else -int(v)
                for u, w, v in zip(a[:n], b[:n], y[:n]))
    return (1 if score > 0 else -1) if score else 2*_below(rng, 2)-1


def unanimous_draws(m, max_unrelated=1):
    """Sufficient plain draw count at c=1 for mean selection error <= 25%.

    Only for the model of Appendix N. The supplied number in [0, 1] must
    bound the magnitude of the population loss difference on an unrelated
    pair. It is a promise, not an observed estimate. Use a Fraction to
    specify a decimal boundary exactly. The default makes no balance
    assumption. Use that many draws and choose_unanimous, not choose.
    """
    if not _integer(m) or int(m) < 10_000:
        raise ValueError("the certificate starts at 10,000 rows")
    if _integer(max_unrelated):
        max_unrelated = int(max_unrelated)
    if (not isinstance(max_unrelated, (int, float, Fraction))
            or isinstance(max_unrelated, bool) or not 0 <= max_unrelated <= 1):
        raise ValueError("the bound must be a real number in [0,1]")
    m = int(m)
    squared = Fraction(max_unrelated)**2*m
    if squared <= Fraction(12, 1000)**2:
        return 3

    def ceiling_root(x):
        z = isqrt(x.numerator//x.denominator)
        return z + (z*z < x)

    by_promise = 5+ceiling_root(25*squared)
    # Binary signs also imply |ab| <= (1+1/sqrt(m))^2 / 4.
    by_support = (30+ceiling_root(Fraction(25*(m+1)**2, m))+3)//4
    return min(by_promise, by_support)


def choose_unanimous(file, plus, minus, rng):
    """Product majority on a plain unanimous release with fair ties."""
    m, n = len(file.left), file.count
    if (hasattr(file, "secondary") or m < 2 or not _integer(n)
            or not (m+1)//2 <= n <= m):
        raise ValueError("use the plain unanimous release")
    if len(plus) != m:
        raise ValueError("predictions must follow every released feature")
    a = disagreement(plus, minus, rng)
    y = _vector(file.right, m, True)
    vote = sum(int(x)*int(b) for x, b in zip(a[:n], y[:n]))
    return (1 if vote > 0 else -1) if vote else 2*_below(rng, 2)-1
