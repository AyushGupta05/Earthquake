"""The five-shift lower-bound family at 10,000 rows (Appendix M).

All calculations use positive integer masses. Each convolution keeps
pointwise lower bounds on the exact probabilities. The missing mass
bounds the possible omitted loss, even after rounding and truncation.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb

SCALE = 10**22
RADIUS = 3900
WIDTH = (2*SCALE.bit_length()+7)//8
DIVISORS = {"first": 1, "frequency": 2, "unanimous": 1, "flag": 5}


def one_group(theta=1):
    """Sum signs and shifts, fixing the true shift to zero by symmetry."""
    assert theta in (-1, 1)
    signs = list(product((-1, 1), repeat=5))
    plus, minus = 100+theta, 100-theta
    blocks = {k: Counter() for k in DIVISORS}
    for x, z in product(signs, repeat=2):
        y = tuple(a*b for a, b in zip(x, z))
        scores = [sum(x[i]*y[(i+j) % 5] for i in range(5)) for j in range(5)]
        k = z.count(1)
        mass = plus**k*minus**(5-k)
        for a, b in product(range(5), repeat=2):
            # Different shifts may have equal scores. Compare the shifts.
            blocks["first"][scores[a]] += mass
            blocks["frequency"][scores[a]+scores[b]] += mass
            blocks["unanimous"][scores[a] if a == b else 0] += mass
            blocks["flag"][scores[a]*(5 if a == b else 1)] += mass

    denominator = 32*25*200**10
    answer = {}
    for name, d in DIVISORS.items():
        pmf = Counter()
        for k in range(6):
            clean = comb(5, k)*plus**k*minus**(5-k)
            for s, v in blocks[name].items():
                pmf[s+d*(2*k-5)] += clean*v
        assert sum(pmf.values()) == denominator
        answer[name] = pmf
    return answer, denominator


def convolve(x, y):
    # Each coefficient of the product is at most SCALE**2.
    assert (1 << (8*WIDTH)) > SCALE**2
    def encode(a):
        return int.from_bytes(b"".join(v.to_bytes(WIDTH, "little")
                                     for v in a), "little")
    a = encode(x)
    c = a*(a if y is x else encode(y))
    n = len(x)+len(y)-1
    left = max(0, n//2-RADIUS)
    b = c.to_bytes(n*WIDTH, "little")
    out = [int.from_bytes(b[i:i+WIDTH], "little")//SCALE
           for i in range(left*WIDTH, (n-left)*WIDTH, WIDTH)]
    assert len(out) % 2 and sum(out) <= SCALE
    return out


def independent_groups(counts, den, d, groups):
    assert groups >= 1
    n = max(map(abs, counts))
    x = [counts[i]*SCALE//den for i in range(-n, n+1)]
    y = [SCALE]
    while groups:
        if groups & 1:
            y = convolve(x, y)
        groups //= 2
        if groups:
            x = convolve(x, x)
    # U uniform on [-1,1]. The integer score is d times the actual vote.
    loss = sum(v*min(2*d, max(0, d-s)) for s, v in
               enumerate(y, start=-(len(y)//2)))
    low = Q(loss, 2*d*SCALE)
    return low, low + Q(SCALE-sum(y), SCALE)


def run():
    pos, den = one_group()
    neg, den2 = one_group(-1)
    assert den == den2
    displayed = {"first": 2742579, "frequency": 2511717,
                 "unanimous": 2509997, "flag": 2473207}
    print("Two draws, c=1, m=10000. Probability enclosures.")
    for name, d in DIVISORS.items():
        pmf = pos[name]
        assert pmf == Counter({-s: n for s, n in neg[name].items()})
        # Check the packing and jitter against an unrounded two-group sum.
        ref = Q(sum(v*w*min(2*d, max(0, d-a-b))
                    for a, v in pmf.items() for b, w in pmf.items()),
                2*d*den**2)
        lo, hi = independent_groups(pmf, den, d, 2)
        assert lo <= ref <= hi
        lo, hi = independent_groups(pmf, den, d, 1000)
        assert hi-lo < Q(1, 10**12)
        assert round(lo*10**7) == round(hi*10**7) == displayed[name]
        if name == "flag":
            assert hi < Q(".2502692")-Q(".0029")
        k = 10**13
        print(name, lo*k//1, -((-hi*k)//1), "in units of 1e-13")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    run()
