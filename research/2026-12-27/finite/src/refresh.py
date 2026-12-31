"""Two matching draws with a known bound on copying the first.

The sampler draws a fresh first assignment. With probability q it
reuses that assignment, otherwise it draws independently again. The
truth is independent of both. Supply rho >= q. No decoder sees the
copy indicator. All votes use the fully centered score and jitter
uniform on [-2,2]. Their guarantees are asymptotic.

Use Fraction or integers for parameters. Set c2=c*c for ordinary
validation with one balanced margin and a gap of at least c/sqrt(m). For balanced accuracy set
c2=4*c*c*delta*(1-delta) with both class shares >= delta and the same minimum gap.
Only summary percentages use floating point.
"""
from dataclasses import replace
from fractions import Fraction as Q
from math import erfc, sqrt

from balanced import _cells, _centered, _values, _vote
from flagged import FlaggedFile, _input
from learning import _integer
from mismatch import _parts


def _probability(value):
    if _integer(value):
        value = Q(int(value))
    elif isinstance(value, Q):
        value = Q(int(value.numerator), int(value.denominator))
    else:
        raise TypeError("use an integer or Fraction")
    if not 0 <= value <= 1:
        raise ValueError("probability outside [0,1]")
    return value


def _geometry(j, x):
    # Left derivative at reciprocal-integer knots.
    if x:
        n = x.denominator//x.numerator
        d = Q(1, n)+Q(1, n+1)
        nu = d*x-Q(1, n*(n+1))
    else:
        d = nu = Q(0)
    q, p = (1+nu)/(1+x), (x-nu)/(1-x)
    info = ((1+x)*q*q+j*(1-x)*p*p)/2
    b = j*p/q
    u = b*b/max(1, j)
    scale2 = 2*(1+x+u*(1-x))
    delta = (1-u)*q/2-(b+(1-b)*d)
    return info, b, scale2, delta


def _increasing(j, x, rho, c2):
    info, _, scale2, delta = _geometry(j, x)
    if delta <= 0 or rho == 1:
        return False
    if not rho:
        return True
    # Compare exp(-y) with a rational by alternating Taylor bounds.
    # A nonzero rational y gives an irrational exponential.
    y = c2*(info-((1+x)/2)**2)
    assert 0 < y < 1
    target = rho*rho*scale2/(4*(1-rho)**2*delta**2)
    k = 0
    term = total = Q(1)
    while True:
        if k % 2 == 0 and total <= target:
            return False
        if k % 2 == 1 and total >= target:
            return True
        k += 1
        term *= -y/k
        total += term


def bracket(m, j, rho, *, c2=1):
    """Rational interval for the maximizing x, including a possible knot.

    Use j=0 for a plain matching, 1 for a bit and 2 for direct access.
    Both x and the total disputed weight vary by at most 1/m**2
    across the returned interval.
    """
    if not (_integer(m) and m >= 2 and _integer(j) and j in (0, 1, 2)):
        raise ValueError("integer m >= 2 and j in {0, 1, 2} required")
    rho, c2 = _probability(rho), _probability(c2)
    if not c2:
        raise ValueError("c2 must be strictly positive")
    j, tol = int(j), Q(1, int(m)**2)
    lo, hi = Q(0), (Q('.2'), Q('.15481'), Q('.1194'))[j]
    if not _increasing(j, lo, rho, c2):
        return lo, lo
    if _increasing(j, hi, rho, c2):
        return hi, hi
    while hi-lo > tol or _geometry(j, hi)[1]-_geometry(j, lo)[1] > tol:
        mid = (lo+hi)/2
        if _increasing(j, mid, rho, c2):
            lo = mid
        else:
            hi = mid
    return lo, hi


def weight(m, j, rho, *, c2=1):
    """Per-edge weight for each disputed proposal actually used."""
    lo, _ = bracket(m, j, rho, c2=c2)
    return _geometry(int(j), lo)[1]/max(1, int(j))


def limiting_error(j, rho, *, c2=1):
    """Numerical limiting probability for display. No finite correction."""
    lo, _ = bracket(10**8, j, rho, c2=c2)
    info = _geometry(int(j), lo)[0]
    scale = sqrt(float(c2)/2)
    return ((1-float(rho))*erfc(scale*sqrt(info))
            + float(rho)*erfc(scale*float(1+lo)/2))/2


def file_choice(file, plus, minus, rng, *, rho, c2=1):
    """Decode sharp.two_file with predictions in the released left order."""
    m = len(file.left)
    binary = isinstance(file, FlaggedFile)
    x, y = _values(plus, minus, file.right, m, rng)
    _, _, flags, n, _ = _parts(replace(file, left=x), rng, binary)
    cells = ((i, i, not flags[i]) for i in range(n))
    w = weight(m, int(binary), rho, c2=c2)
    return _vote(_centered(x, y, cells, w), rng)


def direct_choice(plus, minus, labels, draws, rng, *, rho, c2=1):
    """Two assignments and predictions in the original coordinates."""
    samples, _ = _input(plus, labels, draws, rng, None)
    if len(samples) != 2:
        raise ValueError("two draws required")
    m = len(plus)
    x, y = _values(plus, minus, labels, m, rng)
    w = weight(m, 2, rho, c2=c2)
    return _vote(_centered(x, y, _cells(samples), w), rng)


if __name__ == "__main__":
    print("rho   plain  binary direct (% error)      binary weight   direct weight per edge")
    for rate in ("0", ".05", ".1", ".2", ".3", ".35", ".38", ".39", ".5", "1"):
        r = Q(rate)
        errors = [100*limiting_error(j, r) for j in range(3)]
        b, d = [float(weight(10**8, j, r)) for j in (1, 2)]
        print(f"{rate:>4}  "+" ".join(f"{e:10.7f}" for e in errors)
              +f"     {b:.7f}       {d:.7f}")
