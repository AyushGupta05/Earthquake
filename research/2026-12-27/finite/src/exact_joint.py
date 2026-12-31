"""Exact lower bound for a shared sampler at TV radius 3/10 (Appendix L).

The designs put mass 2/5 on identity and 3/5 on a uniform shuffle
of one half, leaving the other half fixed. The sampler is identical
under both designs. All calculations through risk() use integers.
"""
from collections import Counter
from fractions import Fraction as Q
from math import comb, lcm


def states(n, root):
    """Scale the four half-likelihoods to a common denominator.

    On a half of n rows, x and y count positive signs in the lists and
    z counts positive-positive pairs on the diagonal. Averaging z with
    hypergeometric weights gives the likelihood for a random bijection.
    """
    choose = [comb(n, i) for i in range(n+1)]
    unit = lcm(*choose)
    den = root**n*unit
    pos = [(root+1)**j*(root-1)**(n-j) for j in range(n+1)]
    freq = Counter()
    for x in range(n+1):
        for y in range(n+1):
            counts = [(n-x-y+2*z, comb(x, z)*comb(n-x, y-z))
                      for z in range(max(0, x+y-n), min(x, y)+1)]
            assert sum(v for _, v in counts) == choose[y]
            up = sum(pos[j]*v for j, v in counts)*(unit//choose[y])
            un = sum(pos[n-j]*v for j, v in counts)*(unit//choose[y])
            for j, v in counts:
                freq[(pos[j]*unit, pos[n-j]*unit, up, un)] += choose[x]*v
    assert sum(freq.values()) == 4**n
    for i in range(4):
        assert sum(row[i]*amt for row, amt in freq.items()) == den*4**n
    return [(amt, *row) for row, amt in freq.items()], den


def risk(root):
    """For m=root^2 even, compute the actual Bayes error and clean error."""
    if type(root) is not int or root < 2 or root % 2:
        raise ValueError("positive even root required")
    n = root*root//2
    rows, den = states(n, root)
    clean = Q(sum(freq*min(ip, im) for freq, ip, im, _, _ in rows),
              2*den*4**n)
    error = 0
    for i, (count, ip, im, up, um) in enumerate(rows):
        a, b = 4*ip+3*up, 4*im+3*um
        for j, (mult, jp, jm, vp, vm) in enumerate(rows[:i+1]):
            plus = a*jp+3*ip*vp
            minus = b*jm+3*im*vm
            error += count*mult*(1 if i == j else 2)*min(plus, minus)
    return Q(error, 20*(den*4**n)**2), clean, len(rows)


def check_radius():
    # Enclose delta_1 by integrating alternating Taylor polynomials.
    # The constant 1/sqrt(2*pi) cancels in this ratio.
    from math import factorial
    w = Q(707106781186547524, 10**18)
    u = w+Q(1, 10**18)
    assert w**2 < Q(1, 2) < u**2

    def integral(x, order):
        return sum((-1)**j*(1-x**(2*j+1))/(2**j*factorial(j)*(2*j+1))
                   for j in range(order+1))
    lo = integral(u, 13)/(2*integral(Q(1, 2), 12))
    hi = integral(w, 12)/(2*integral(Q(1, 2), 13))
    assert Q("0.27052832585648") < lo < hi < Q("0.27052832585650")
    print("Critical radius, c=1:", float(lo), float(hi))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    check_radius()
    for root in (2, 4, 6, 8):
        err, baseline, profiles = risk(root)
        print(root**2, "rows,", profiles, "profiles. Bayes / clean / gap:",
              float(err), float(baseline), float(err-baseline))
    assert profiles == 1785
    assert Q(".24376523437898") < err < Q(".24376523437899")
    assert Q(".24059921749534") < baseline < Q(".24059921749535")
    assert err > baseline
