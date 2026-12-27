"""Small witnesses for the information bounds, with no empirical inputs.

The full-information and group procedures here operate on the constructed
population parameters. They are proof devices, not earthquake calibrators.
"""
from __future__ import annotations

from decimal import Context, Decimal, localcontext
from fractions import Fraction as Q
from math import ceil, comb


def family(a):
    a = tuple(map(Q, a))
    if len(a) < 2 or sum(a) != len(a) or min(a) < 0 or max(a) > Q(5, 2):
        raise ValueError("Outside the continuous family")
    return a


def outcomes(a, q):
    """Ordinary increase divided by p, and absolute gain on the high subset."""
    a = family(a)
    q = tuple(map(Q, q))
    if len(a) != len(q) or min(q) < 0 or max(q) > 1:
        raise ValueError("One legal action per positive group required")
    gain = sum(x * v for x, v in zip(a, q, strict=True)) / len(a)
    return sum(Q(5, 2) * v + v * v / 12 for v in q) / len(a) - 2 * gain, gain


def price(g):
    g = Q(g)
    if not 0 <= g <= 1:
        raise ValueError("Gain outside [0, 1]")
    return g / 2 + g * g / 12


def top_move(a):
    """Any-benefit rule on the full family, assuming a known maximizing group."""
    a = family(a)
    if a[-1] != max(a):
        raise ValueError("The last group must maximize high mass")
    t = min(1, max(0, 12 * (a[-1] - Q(5, 4))))
    return (0,) * (len(a) - 1) + (t,)


def exact_failure(n, p=Q(1, 1000)):
    """Minimax failure in the four-score pair below the common-action price.

    Ties in the likelihood test are randomized fairly. With no informative
    high observation, 31 and 7 units of negative mass favor opposite laws.
    We sum the unnormalized binomial tails with integers, including ties.
    """
    if not isinstance(n, int) or n < 0:
        raise ValueError("Need a nonnegative integer observation count")
    p = Q(p)
    if not 0 < p <= Q(1, 3):
        raise ValueError("Bad prevalence")
    den = 24 * p.denominator
    left, right = 31 * p.numerator, 7 * p.numerator
    neutral = den - 62 * p.numerator
    # e_j is twice the mass on positive random-walk positions plus the tie
    # mass after j informative negatives. At ±1 the two inward flows cancel.
    e, total, prefactor = 1, 0, neutral ** n
    for j in range(n + 1):
        total += prefactor * e
        if j < n:
            tie = 0 if j % 2 else comb(j, j // 2) * (left * right) ** (j // 2)
            e = (left + right) * e + (right - left) * tie
            prefactor = prefactor * (n - j) // (neutral * (j + 1))
    return Q(total, 2 * den ** n)


def rounded_null(u):
    """Round 1+u to eighths without changing the mean or removing its zeros."""
    u = tuple(map(Q, u))
    if not u or sum(u) or max(map(abs, u)) > 1:
        raise ValueError("Need a centered cube point")
    values = [(1 + v) * 8 for v in u]
    down = [int(v) for v in values]
    need = len(u) * 8 - sum(down)
    indices = sorted(range(len(u)), key=lambda i: values[i] - down[i], reverse=True)
    for i in indices[:need]:
        down[i] += 1
    return tuple(Q(v, 8) for v in down)


def flags(a, g, estimate=None):
    """Binary masks used in the two finite-response existence arguments."""
    a = family(a)
    g = Q(g)
    if not 0 < g <= 1 or 4 * sum(x > 0 for x in a) > 3 * len(a):
        raise ValueError("Require the strong-action promise and a positive target")
    z = a if estimate is None else tuple(map(Q, estimate))
    if len(z) != len(a) or any(abs(x - y) > Q(1, 240) for x, y in zip(a, z, strict=True)):
        raise ValueError("Expected a simultaneous 1/240 error bound")
    if g > Q(1, 2):
        if z != a:
            raise ValueError("Use exact support for this range")
        return tuple(int(x > 0) for x in a)
    threshold = Q(13, 10) if g <= Q(1, 128) else Q(1, 4)
    return tuple(int(x >= threshold) for x in z)


def good_blocks(mask, g):
    """The public partition, plus the sufficiently dense blocks for one input."""
    g, k = Q(g), len(mask)
    if not k or not 0 < g <= Q(1, 128) or any(x not in (0, 1) for x in mask):
        raise ValueError("Need binary flags and a small positive gain")
    width = ceil(128 * k * g)
    count = k // width
    for j in range(count):
        left = j * width
        right = k if j + 1 == count else left + width
        yield range(left, right), 128 * sum(mask[left:right]) >= right - left


def design(k, g, delta, targets=1):
    """Sufficient iid high count for the batch construction, using natural logs."""
    if (not isinstance(k, int) or k < 2 or not isinstance(targets, int) or targets < 1
            or not 0 < g <= Q(1, 4) or not 0 < delta <= Q(1, 4)):
        raise ValueError("Invalid bound parameters")
    m = ceil(4 * k * Q(g))
    # Bracket both the division and the correctly rounded logarithm.
    # A fixed precision can add a batch arbitrarily close to an integer.
    # A box with 2**k corners also controls any number of environments.
    forms = 2 ** k if targets.bit_length() >= k else 2 * targets
    ratio = (forms + 1) / Q(delta)
    precision = 50
    while True:
        with localcontext(Context(prec=precision)):
            x = Decimal(ratio.numerator) / Decimal(ratio.denominator)
            lo = Q(x.next_minus().ln().next_minus())
            hi = Q(x.next_plus().ln().next_plus())
        repetitions = ceil(31752 * hi / m)
        if repetitions == ceil(31752 * lo / m):
            return m, repetitions
        # Since ratio is rational and > 1, its log cannot be rational.
        precision *= 2


def visits(ids, k, m):
    """Group fractions for a fixed list of high-group IDs, indexed from zero."""
    if (not isinstance(k, int) or not isinstance(m, int) or k < 2 or not 1 <= m <= k
            or not len(ids) or len(ids) % m):
        raise ValueError("Provide complete nonempty batches")
    hits = [0] * k
    for start in range(0, len(ids), m):
        for j in set(ids[start:start + m]):
            if not isinstance(j, int) or not 0 <= j < k:
                raise ValueError("Invalid high group")
            hits[j] += 1
    return tuple(Q(h, len(ids) // m) for h in hits)


def aligned(a, costs, savings, *, ignore_small=False):
    """Check tied upper sets. Allowing small groups requires a larger margin."""
    floor, margin = (Q(1, 128), Q(1, 4)) if ignore_small else (0, Q(1, 12))
    a = family(a)
    c, r = tuple(map(Q, costs)), tuple(map(Q, savings))
    if len(a) != len(c) or len(a) != len(r) or max(map(abs, c + r)) > 3:
        raise ValueError("Invalid cost or gain vectors")
    for t in {x for x in a if x > floor}:
        top = [i for i, x in enumerate(a) if x >= t]
        if (sum(c[i] for i in top) > -margin * len(top)
                or sum(r[i] - a[i] for i in top) < 0):
            return False
    return True


def expected(a, m, value):
    """Expected sum of the contributions for groups represented in one batch."""
    a = family(a)
    if not isinstance(m, int) or not 1 <= m <= len(a):
        raise ValueError("Invalid batch size")
    return sum(Q(t) * (1 - (1 - x / len(a)) ** m)
               for x, t in zip(a, value, strict=True))


if __name__ == "__main__":
    for n in (1151, 1320, 1321, 1400):
        err = exact_failure(n)
        print(n, f"{float(err):.12f}", "passes" if err <= Q(1, 20) else "fails")
    print("Common price divided by p at 5%:", price(Q(3, 40)))
    m, reps = design(100, Q(3, 40), .05)
    print("Illustrative sufficient high count for 100 groups, one environment:", m * reps)
