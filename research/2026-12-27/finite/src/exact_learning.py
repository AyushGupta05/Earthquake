"""Exact small example and algebraic checks for the learning theorems.

Pure integer enumeration, not simulation. With four known pairs and a random
cyclic shift of four more, enumerate every histogram of four shift draws.
Condition on the true shift. The eight true product signs are independent,
positive with probability 5/8 at the positive parameter. Left signs are fair.
"""
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from math import comb, factorial, lcm
from numbers import Integral

RULES = {
    "reference": (0, 0, 0, 0, 0),
    "raw": (0, Q(1, 4), Q(1, 2), Q(3, 4), 1),
    "majority": (0, 0, 0, 1, 1),
    "unanimous": (0, 0, 0, 0, 1),
    "nonlinear": (0, Q(1, 384), Q(1, 24), Q(1, 4), 1),
}


def _index(n, minimum=1):
    """Normalize fixed-width integer indices before arithmetic."""
    if (not isinstance(n, Integral) or isinstance(n, bool)
            or getattr(getattr(n, "dtype", None), "kind", "i") not in "iu"
            or int(n) < minimum):
        raise ValueError(f"integer >= {minimum} required")
    return int(n)


def _histograms(j):
    for h in product(range(5), repeat=j):
        if sum(h) == 4:
            n = factorial(4)
            for k in h:
                n //= factorial(k)
            yield h + (0,)*(4-j), Q(n, j**4)


@lru_cache(None)
def _residual(truth):
    """Joint law of the four sums of products, in units 1/(16*8**4)."""
    mass = Counter()
    for x in product((-1, 1), repeat=4):
        for w in product((-1, 1), repeat=4):
            y = [x[j-truth]*w[j-truth] for j in range(4)]
            scores = tuple(sum(x[i]*y[(i+q) % 4] for i in range(4)) for q in range(4))
            n = w.count(1)
            mass[scores] += 5**n*3**(4-n)
    assert sum(mass.values()) == 16*8**4
    return mass


@lru_cache(None)
def _sign_given(weights, truth):
    scale = lcm(*(w.denominator for w in weights))
    units = tuple(int(w*scale) for w in weights)
    err = 0
    for scores, count in _residual(truth).items():
        vote = sum(a*b for a, b in zip(units, scores))
        for n in range(5):
            # Conditional probability that vote + clean + U <= 0, U uniform.
            total = vote+(2*n-4)*scale
            err += (count*comb(4, n)*5**n*3**(4-n)
                    * max(0, min(2*scale, scale-total)))
    return Q(err, 2*scale*16*8**8)


def exact(j, method):
    """Sign error and normalized per-response excess, uniformly over j shifts."""
    j = _index(j)
    if j not in (1, 2, 3, 4):
        raise ValueError("support size from 1 to 4 required")
    table = RULES[method]
    sign, square = Q(0), Q(0)
    for histogram, mass in _histograms(j):
        weights = tuple(table[n] for n in histogram)
        sign += mass * sum(_sign_given(weights, a) for a in range(j))/j
        square += mass * sum(w*w-Q(2, j)*w for w in weights)/2
    assert 0 <= sign <= 1
    return sign, square


def weights(t):
    """Small-t reference only. Exact denominators have exponentially many bits."""
    t = _index(t)
    w = [Q(0)]*(t+1)
    w[t] = Q(1)
    for j in range(t-1, 0, -1):
        w[j] = Q(t-j, j+1)*w[j+1]**2
    return tuple(w)


def hard_lower(t):
    """Equal halves, each >=4. Prior on orientations, squared response loss."""
    t = _index(t, 4)
    return Q(t-1, 2*t)**t/(2*t)


def soft_upper(t):
    """Equal halves. Universal quadratic upper bound for small t."""
    t = _index(t, 2)
    return t*weights(t)[1]**2/2


def moment_audit(t):
    """Exact checks of the multiscale prior for small t."""
    t = _index(t, 3)
    b = 1024*t
    e = [2**(i+1)-2-i for i in range(t+1)]
    f = [e[t-1]-e[t-j] for j in range(t+1)]
    atoms = []
    for j in range(2, t):
        slope = f[j+1]-f[j]
        atoms.append((Q(1, b**slope), Q(1, b**(f[j]-j*slope))))
    atoms.append((Q(0), 1-sum(w for _, w in atoms)))
    assert all(0 <= p < 1 and w > 0 for p, w in atoms)

    def moment(i, l=0):
        return sum(w*p**i*(1-p)**l for p, w in atoms)
    ht = moment(t)
    assert moment(t+1) <= ht/b
    for j in range(2, t+1):
        assert 1 <= moment(j)*b**f[j] <= 3
    a = [moment(j, t-j) for j in range(t+1)]
    v = [moment(j+1, t-j) for j in range(t+1)]
    integrated = t*v[1]**2/(a[0]+t*a[1])
    integrated += sum(comb(t, j)*v[j]**2/a[j] for j in range(2, t))
    assert integrated <= 40*Q(t, b)*ht


def verify():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    assert RULES['nonlinear'] == weights(4)
    for t in range(2, 13):
        w = weights(t)
        for j in range(1, t):
            assert 0 <= w[j] <= Q(1, t)
            assert comb(t, j+1)*w[j+1]**2 == comb(t, j)*w[j]
    for t in range(3, 11):
        moment_audit(t)
    print("shifts method exact_sign_error exact_quadratic_excess")
    for j in range(1, 5):
        for method in RULES:
            sign, square = exact(j, method)
            print(j, method, sign, square)
    print("quadratic comparison at four draws")
    print("best variable-size hard minimax lower bound", hard_lower(4))
    print("nonlinear worst-case upper bound", soft_upper(4))
    assert hard_lower(4) > 180*soft_upper(4)


if __name__ == "__main__":
    verify()
