"""Exact risk and bounds on the uniform residual example in Section 4.

One analytic calculation at m=64, t=8, c=1. The residual truth and
samples are independent uniform permutations. No simulation.
"""
from fractions import Fraction as Q
from math import comb, perm

import flagged
from learning import integer_weights


D = 32
T = 8


def plus_count(n, positive):
    """Bin(n,positive/16) probabilities times 16**n."""
    return [comb(n, j)*positive**j*(16-positive)**(n-j) for j in range(n+1)]


def multiply(a, b):
    result = [0]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    result[i+j] += x*y
    return result


def raw_risk():
    # C is the clean positive-product count. S counts residual ++ pairs
    # across all eight draws. Given residual totals a,b, the score is
    # 2(C-a-b)+S/2. Integrate the uniform perturbation and clean signs.
    clean_counts = plus_count(D, 9)
    clean = Q(sum(clean_counts[:D//2])*2+clean_counts[D//2], 2*16**D)
    costs = {z: sum(n*min(4, max(0, 2-4*c+z))
                    for c, n in enumerate(clean_counts))
             for z in range(-D*T, D*T+1)}
    result = Q(0)
    joint_mass = 0
    for a in range(D+1):
        # Right positives given a left positives. Align by the truth.
        counts = multiply(plus_count(a, 9), plus_count(D-a, 7))
        for b, multiplicity in enumerate(counts):
            joint = comb(D, a)*multiplicity
            joint_mass += joint
            single = [comb(a, j)*comb(D-a, b-j) if j <= b else 0
                      for j in range(a+1)]
            assert sum(single) == comb(D, b)
            total = single
            for _ in range(3):
                total = multiply(total, total)
            assert sum(total) == comb(D, b)**T
            weighted = sum(n*costs[4*(a+b)-s] for s, n in enumerate(total))
            result += Q(joint*weighted, sum(total))
    assert joint_mass == 2**D*16**D
    return clean, result/(4*16**D*joint_mass)


def deviations():
    """Bound the change from the clean decision by half the added weight."""
    h, w = integer_weights(T, 2*D)
    assert h == 805306368
    assert w == (0, 0, 0, 0, 0, 8024, 3595117, 100663296, h)
    assert flagged._jump(2*D, T, 2*D) == 0
    binary = (0,)+tuple(flagged._weight(T, 0, j, h) for j in range(1, T))+(h,)
    assert binary == (0, 0, 0, 1, 20344, 2862118, 43826196, 230087533, h)
    direct = bit = unanimous = Q(0)
    for j in range(T+1):
        prob = Q(comb(T, j)*(D-1)**(T-j), D**T)
        direct += prob*Q(w[j], h)
        # The actual trim can only lower the total. Unanimous links stay.
        inclusion = 1 if j == T else Q(j, T*2**(T-j))
        bit += prob*Q(binary[j], h)*inclusion
        unanimous += prob*(j == T)
    # Before carrying any secondary, >=8 rows must agree on the level.
    # Union bound over the 7 possible repeat draws for each of 8 rows.
    trim_bound = sum(Q(T*comb(D, T)*comb(T-1, j-1)**T*binary[j],
                       2*h*2**(T-j)*perm(D, T)**(j-1)) for j in range(1, T))
    assert trim_bound < Q(3434, 10**19)
    print("Binary vs unanimity gap upper bound:", trim_bound, float(trim_bound))
    return {name: v*D*D/2 for name, v in
            (("direct", direct), ("binary", bit), ("unanimous", unanimous))}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without optimization to enable assertions")
    clean, raw = raw_risk()
    bounds = deviations()
    print("Clean risk:", clean, float(clean))
    print("Raw risk:", raw, float(raw))
    for name, bound in bounds.items():
        print(name, "absolute deviation at most", bound, float(bound))
        assert raw-clean-bound > Q(736, 100000)
    assert bounds["direct"] < Q(7858, 10**11)
    assert bounds["binary"] < Q(3823, 10**10)
    assert bounds["unanimous"] == Q(1, 2*D**6)
