"""Same-law comparison of sign decisions from two draws at 10,000 rows.

Whole groups of 16 use translations of four binary coordinates. The
support size is sampled once per group. We average over this design
prior, both draws, truth and values. All reported intervals include
lost mass. The fractional weights are those returned by sharp.py.
"""
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from math import comb, gcd

from sharp import disputed_weight

M = 10000
K = 5008
GROUPS = 312
SCALE = 10**26


def convolution(a, b):
    out = Counter()
    for i, u in a.items():
        for j, v in b.items():
            out[i+j] += u*v
    return out


def power(a, n):
    ans = Counter({0: 1})
    for _ in range(n):
        ans = convolution(ans, a)
    return ans


def block(width, alternatives, truth):
    """Align the first draw. Alternative and truth are relative shifts."""
    mass = Counter()
    for x, z in product(product((-1, 1), repeat=width), repeat=2):
        y = tuple(x[i ^ truth]*z[i ^ truth] for i in range(width))
        score = sum(x[i]*y[i ^ j] for j in alternatives for i in range(width))
        h = z.count(1)
        mass[score] += 101**h*99**(width-h)
    assert sum(mass.values()) == 400**width
    return power(mass, 16//width)


def mix(a, b, q):
    assert sum(a.values()) == sum(b.values()) == 400**16
    out = {k: q.numerator*a[k]+(q.denominator-q.numerator)*b[k]
           for k in a.keys() | b.keys()}
    scale = gcd(*out.values())
    return {k: v//scale for k, v in out.items() if v}


@lru_cache(maxsize=1)
def clean():
    """Binomial coefficients by exact recurrence. Floor only for storage."""
    weight = 99**K
    den = 200**K
    keep = {}
    for i in range(K+1):
        w = SCALE*weight//den
        if w:
            keep[2*i-K] = w
        if i < K:
            weight, rem = divmod(weight*101*(K-i), 99*(i+1))
            assert rem == 0
    assert weight == 101**K
    return keep


def tables(cell, start, selected):
    """One integer rounding per score at each convolution, always down."""
    kept = {}
    den = sum(cell.values())
    prev = start
    for n in range(max(selected)+1):
        if n:
            next_mass = {}
            for i, u in prev.items():
                for j, v in cell.items():
                    next_mass[i+j] = next_mass.get(i+j, 0)+u*v
            prev = {i: z for i, v in next_mass.items() if (z := v//den)}
        if n in selected:
            assert sum(prev.values()) <= SCALE
            kept[n] = prev
    return kept


def loss(clean_scores, extra, weights):
    """Sum the exact jitter loss on the retained lower masses, with prefixes."""
    lo = min(clean_scores)
    hi = max(clean_scores)
    prefix = [0]
    for i in range(lo, hi+1):
        prefix.append(prefix[-1]+clean_scores.get(i, 0))
    den = SCALE**2
    for name, weight in weights.items():
        h, w = weight.denominator, weight.numerator
        cost = 0
        for t, mass in extra.items():
            # Full error on a <= -1-w*t/h. At most two partial atoms after it.
            a = (-h-w*t)//h
            full = prefix[min(len(prefix)-1, max(0, a-lo+1))]
            num = full*(2*h)
            for i in (a+1, a+2):
                num += max(0, h-h*i-w*t)*clean_scores.get(i, 0)
            cost += mass*num
        lower = Q(cost, 2*h*den)
        upper = lower+1-Q(prefix[-1]*sum(extra.values()), den)
        yield name, (lower, upper)


def check_loss():
    a = {-5: 7, -2: 31, 0: 5, 4: 83}
    b = {-12: 13, -2: 28, 0: 4, 8: 2}
    for w in (Q(0), Q(1, 5), Q(1, 2), Q(3, 7), Q(1)):
        ref = sum(u*v*max(0, min(2, 1-i-w*t))
                  for i, u in a.items() for t, v in b.items())
        _, (lo, hi) = next(loss(a, b, {"test": w}))
        assert lo == Q(ref, 2*SCALE**2)
        assert hi-lo == 1-Q(sum(a.values())*sum(b.values()), SCALE**2)


def comparison(r, x):
    """Mix sizes r,r+1 to have mean reciprocal x. The endpoint uses only r."""
    assert Q(1, r+1) <= x <= Q(1, r)
    nu = (Q(1, r)+Q(1, r+1))*x-Q(1, r*(r+1))
    p = (x-nu)/(1-x)
    aligned = block(1, (0,), 0)
    wrong = block(2, (0,), 1)
    paired = block(2, (0, 1), 0)
    displaced = block(4, (0, 1), 2)
    assert paired == block(2, (0, 1), 1)
    assert displaced == block(4, (0, 1), 3)
    shared = mix(aligned, wrong, nu/x)
    binary = mix(aligned, wrong, p)
    direct = mix(paired, displaced, 2*p)
    a, b = x.numerator, x.denominator
    probabilities = [comb(GROUPS, j)*a**j*(b-a)**(GROUPS-j) for j in range(GROUPS+1)]
    den = b**GROUPS
    assert sum(probabilities) == den
    take = {j for j, w in enumerate(probabilities) if w*SCALE >= den}
    rest = {GROUPS-j for j in take}
    common = tables(shared, clean(), take)
    first = tables(binary, {0: SCALE}, rest)
    both = tables(direct, {0: SCALE}, rest)

    weights = {"first": Q(1), "unanimous": Q(0), "one-fifth": Q(1, 5),
               "binary": disputed_weight(M, 1)}
    direct_weights = {"frequency": Q(1, 2), "direct": disputed_weight(M, 2)/2}
    omitted = den-sum(probabilities[j] for j in take)
    values = {key: [Q(0), Q(omitted)] for key in weights.keys() | direct_weights.keys()}
    for j in take:
        for pmf, rules in ((first, weights), (both, direct_weights)):
            for name, (lo, hi) in loss(common[j], pmf[GROUPS-j], rules):
                values[name][0] += probabilities[j]*lo
                values[name][1] += probabilities[j]*hi
    return {key: tuple(v/den for v in values[key]) for key in
            ("first", "frequency", "unanimous", "one-fifth", "binary", "direct")}


def run():
    check_loss()
    assert K+16*GROUPS == M
    # Regression values in units of 1e-12, rounded down.
    targets = [
        [226532637112, 211254561629, 235102304049, 227822476322, 228576740557, 224890474523],
        [274057473288, 250991727208, 250798856070, 247122946405, 247274048508, 244715411888],
        [281619849283, 257600025216, 249986817081, 247674904195, 247624674519, 245572572304],
        [283636787065, 259377039889, 249648099214, 247729795926, 247621730628, 245716727258],
        [287614937100, 262900358200, 248712802861, 247632575092, 247402053221, 245812574568],
        [297372630546, 271648141537, 245318584913, 246552948942, 245985914362, 245275037338],
    ]
    cases = [(2, Q(1, 2)), (5, Q(1, 5)), (6, Q(".15481")),
             (7, Q(1, 7)), (8, Q(".1194")), (16, Q(1, 16))]
    for (r, x), target in zip(cases, targets, strict=True):
        row = comparison(r, x)
        print("sizes", r if x == Q(1, r) else (r, r+1), "E reciprocal", x)
        for (name, (lo, hi)), value in zip(row.items(), target, strict=True):
            assert 0 < lo <= hi < 1 and hi-lo < Q(1, 10**17)
            scale = 10**12
            assert value < lo*scale <= hi*scale < value+1
            print(name, lo*scale//1, -((-hi*scale)//1), "in units of 1e-12")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    run()
