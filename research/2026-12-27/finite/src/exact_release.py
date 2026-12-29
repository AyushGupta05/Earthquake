"""Exact check of the rounded eight-draw rule and the cost of erasing flags.

Sixteen diagonals. Eight are permanent. The other eight appear jointly
with probability 1/3 in each independent assignment, including truth.
The optimal sign risks below give the analyst the law of this example
and use a fixed release policy. They do not optimize the selection.
"""
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from math import comb

from flagged import _trim, _weight
from learning import integer_weights


def _bin(n, a):
    """Binomial probability numerators with denominator 8**n."""
    return tuple(comb(n, k)*a**k*(8-a)**(n-k) for k in range(n+1))


BALLOTS = tuple(Q(comb(8, j)*2**(8-j), 3**8) for j in range(9))


def retained():
    """Mass of s retained optional pairs, with s=8 primary and s=1..7 flagged."""
    q = [Q(0)]*9
    q[8] = BALLOTS[8]
    for j in range(1, 8):
        q[_trim(8, 8, j)] += BALLOTS[j]*Q(j, 8)*Q(1, 2**(8-j))
    q[0] = 1-sum(q)
    return tuple(q)


@lru_cache(None)
def _vote(s, w, theta):
    h, num = w.denominator, w.numerator
    loss = 0
    for i, a in enumerate(_bin(8, 4+theta)):
        # A single hidden truth activation is shared by the optional pairs.
        for j, (b, d) in enumerate(zip(_bin(s, 4+theta), _bin(s, 4))):
            score = (2*i-8)*h + (2*j-s)*num
            loss += a*(b+2*d)*min(2*h, max(0, h-theta*score))
    return Q(loss, 2*h*3*8**(8+s))


def votes(theta):
    """Signed-parameter errors under the different declared votes."""
    if theta not in (-1, 1):
        raise ValueError("sign must be -1 or +1")
    theta = int(theta)
    h, direct = integer_weights(8, 16)
    q = retained()
    b = [0]+[_weight(8, 0, i, h) for i in range(1, 8)]+[h]
    return {
        "clean": _vote(0, Q(0), theta),
        "unanimous": sum(p*_vote(8, Q(int(j == 8)), theta)
                         for j, p in enumerate(BALLOTS)),
        "unit": sum(p*_vote(s, Q(1), theta) for s, p in enumerate(q)),
        "flagged": sum(p*_vote(s, Q(b[s], h), theta) for s, p in enumerate(q)),
        "nonlinear": sum(p*_vote(8, Q(direct[j], h), theta)
                         for j, p in enumerate(BALLOTS)),
        "raw": sum(p*_vote(8, Q(j, 8), theta) for j, p in enumerate(BALLOTS)),
    }


@lru_cache(None)
def _suffix(g, r):
    """Joint positive counts after separate shuffles. Denominator 2**g * 8**g."""
    table = Counter()
    for left in range(g+1):
        for i, a in enumerate(_bin(left, r)):
            for j, b in enumerate(_bin(g-left, 8-r)):
                table[left, i+j] += comb(g, left)*a*b
    assert sum(table.values()) == 16**g
    return table


def _law(s, theta, flags, full):
    """Both visible class counts (or their sum), and the two suffix counts."""
    g = 8-s if full else 0
    total = 3*8**(8+s)*16**g
    result = Counter()
    for activation, weight in ((1, 1), (0, 2)):
        r = 4+activation*theta
        for i, a in enumerate(_bin(8, 4+theta)):
            for j, b in enumerate(_bin(s, r)):
                # When s=8 all links are unanimous and the bit is always zero.
                key = (i, j) if flags and 0 < s < 8 else (i+j,)
                for counts, mass in _suffix(g, r).items():
                    result[key+counts] += weight*a*b*mass
    assert sum(result.values()) == total
    return result, total


def optimal(*, flags, full):
    """Balanced Bayes risk for the identical selector, given the law."""
    risk = Q(0)
    for s, weight in enumerate(retained()):
        neg, total = _law(s, -1, flags, full)
        pos, other = _law(s, 1, flags, full)
        assert total == other and neg.keys() == pos.keys()
        risk += weight*Q(sum(min(neg[z], pos[z]) for z in neg), 2*total)
    return risk


def verify():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    results = votes(1)
    assert votes(-1) == results
    assert tuple(q*6561 for q in retained()) == (6433, 1, 7, 21, 35, 35, 21, 7, 1)
    assert results["flagged"] == Q(88229751754752572056447, 363087263602825104457728)
    print("decision exact_error decimal_error")
    for name, p in results.items():
        print(name, p, format(float(p), ".10f"))
    for full in (False, True):
        a = optimal(flags=False, full=full)
        b = optimal(flags=True, full=full)
        assert b < a < 1
        if full:
            assert a == Q(2636180013357925109, 11080543933191684096)
            assert b == Q(328972258698736063, 1385067991648960512)
        else:
            assert a == results["unit"]
            assert b == Q(2626735530344771, 10820843684757504)
        for name, p in (("erased", a), ("aligned", b)):
            print("full" if full else "prefix", name, p, format(float(p), ".10f"))


if __name__ == "__main__":
    verify()
