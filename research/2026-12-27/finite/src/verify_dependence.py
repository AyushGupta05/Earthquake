"""Exact checks of the two-row sensitivity and the lower construction.

Run with assertions enabled. All comparisons are rational. Only printing
uses a binary floating-point conversion.
"""
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product

from verify_few import norm1, phi, pi0, risk, root
from verify_sharp import parameters


def setup(j):
    if not j:
        x, b, d, n, i = Q(".2"), Q(0), Q("1.2"), Q("1.04"), Q(".52")**2/Q(".6")
        return x, x, b, b, d, d, n, n, i, i
    return parameters(j, False)[2:]


def states(j, a, e, b, b2, k, l, h, cap):
    """Correct two-row functions by terms with the same expectation."""
    if j == 1:
        p = (a+b*(l-e))/2-2*cap
        pp = (a-e)/2-p
        z = a/2-2*cap-pp
        q, qq = -e*b+h*b2-2*p, -pp-z
        row = [0, cap, 0, z, 0]
    else:
        p = pp = (a-e)/4
        q = qq = (-k+l+h-cap)/2
        z = (a+e+b*(l-e))/4-2*cap
        row = [0, cap, z, z, 0]
    assert min(row) >= 0 and max(row) <= cap
    # State = (first hits truth, second hits truth, proposals agree).
    s = [(1, 1, 1), (0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, 0)]

    def cost(i, u, side):
        t, v = s[i][side], s[i][2]
        r, w = s[u][side], s[u][2]
        # Use a separate endpoint for b^2 to keep the proof multiaffine.
        y, z = t*(v+b*(1-v)), r*(w+b*(1-w))
        yz = t*r*(v*w+b*(v+w-2*v*w)+b2*(1-v)*(1-w))
        return a*(v+w)/2-e*(y+z)/2-k*v*w+l*(v*z+w*y)/2+h*yz

    for i, u in combinations_with_replacement(range(5), 2):
        f = cost(i, u, 0)
        if j != 1:
            f = (f+cost(i, u, 1))/2
        t, r, _ = s[i]
        tt, rr, _ = s[u]
        f -= p*(t+tt)+pp*(r+rr)+q*t*tt+qq*r*rr+row[i]+row[u]
        assert 0 <= f <= cap, (j, i, u, f, cap)


def upper(j):
    x, X, b, B, d, D, n, N, info, _ = setup(j)
    k, l, h, cap, uniform, one = map(Q, [
        (".15", ".17", ".26", ".15331", ".158", ".127"),
        (".145", ".145", ".272", ".14158", ".148", ".117"),
        (".145", ".145", ".28", ".13673", ".144", ".114")][j])
    slope = n/(2*D)+2*k*x-l*(N-1), N/(2*d)+2*k*X-l*(n-1)
    linear = 1+l*x+2*h*(n-1), 1+l*X+2*h*(N-1)
    for a, e, y, z in product(slope, linear, (b, B), (b*b, B*B)):
        states(j, a, e, y, z, k, l, h, cap)
    factor = cap*Q(10001, 5000)**2/root(2*(1-B*B/max(1, j))*d)[0]
    assert factor*norm1 < uniform and factor*phi(info)[1] < one
    print("Two-row bounds at format", j, float(factor*norm1), float(factor*phi(info)[1]))


def finite():
    direct = Q(".24601603073")
    binary = Q(".247832558")
    m = 10000
    assert binary+Q(".117")*Q(".017")+Q("1.1")/m+Q(1, m*m) < Q(".25")
    assert direct+Q(".114")*Q(".017")+Q(4, m)+Q(1, m*m) < Q(".25")
    assert risk(Q(1, 2))[1]+(Q(1, 108)+Q(".017")/24)/root(pi0)[0]+Q("1.1")/m < Q(".2462")
    m = 50000
    assert direct+Q(".114")*Q(".0009")+Q(4, m)+Q(1, m*m) < Q(".2462")
    assert direct+Q(".114")*Q(".0014")+Q("1.1")/m+Q(1, m*m) < Q(".2462")


def lower(j):
    x, X, b, B, _, _, _, _, s, S = setup(j)
    r = (5, 6, 8)[j]
    chi = (0, Q(r-2, 2), 2*(r-2))[j]
    w, W = b/max(1, j), B/max(1, j)
    d = (1+x+j*(1-X)*w*w)/2
    D = (1+X+j*(1-x)*W*W)/2
    a = root(s)[0]*phi(S)[0]*(1+w*w*chi)/(4*r*D)
    A = root(S)[1]*phi(s)[1]*(1+W*W*chi)/(4*r*d)
    rounded = Q((".01781540", ".01613813", ".01421469")[j])
    assert rounded-Q(5, 10**9) < a <= A < rounded+Q(5, 10**9)
    print("Constructive lower slope at format", j, float(a), float(A))


def positive_transition(j):
    """Check the symmetrized positive-semidefinite perturbation bound."""
    from verify_unanimity import bernstein
    x, X, b, B, d, _, n, N, info, _ = setup(j)
    k, l, h, cv, ch = map(Q, [
        (".15", ".17", ".26", "1.32", ".64"),
        (".145", ".145", ".272", "2.5", "1.47"),
        (".145", ".145", ".28", "1.8", ".88")][j])
    g, G = 1-B, 1-b
    reserve = Q(".015")
    a = N/(2*d)+2*k*X-l*(n-1)
    assert k-reserve >= l*G/2 and (l+h*g)*g >= k-reserve
    constant = l+h*(1-b*b)-k+reserve
    size = root(2*(1-B*B/max(1, j))*d)[0]
    factor = Q(10001, 5000)*(a+constant**2/(4*reserve))/size
    assert norm1*factor < 1 and phi(info)[1]*factor < Q(".8")
    cutoff = (k-reserve)/(l*G+h*G*G)
    assert Q(".26") < cutoff < 1
    assert Q(".87")*Q(".9")**2 > Q(".64")
    assert Q(".01")*Q(".4") < Q(".1")*Q(".6")**2*Q(".4")
    assert Q(".90")*Q(".9997")**2 > Q(".899")
    assert Q(".0003")*Q(".9")*(Q(".9")-Q(1, 8))*(Q(".9")-Q(1, 9)) > Q(1, 7056)
    grid = sorted(set([cutoff, *map(Q, [".26", ".4", ".6", ".8", ".9", "1"])]))
    bounds = []
    for left, right in zip(grid, grid[1:]):
        for mode in range(3):
            def value(p):
                base = -k+l*G*p+h*(B*B+2*B*G*p)
                w1 = base+h*G*G*(p+2*p*p)
                w2 = base+3*h*G*G*p*p
                w = [0, w1, w1+w2][mode]
                v = ((l*G+h*G*G)*p-k+reserve)**2/(4*h*g*g) if left >= cutoff else 0
                if j:
                    delta = (p-Q(1, 4+2*j))*(p-Q(1, 5+2*j))
                    t = delta
                else:
                    delta = (p-Q(".2"))*(p-Q(7, 30))
                    t = p*(p-Q(".2"))
                credit = Q(".899") if j == 2 and left >= Q(".9") else ch
                penalty = p*(g*delta-cv*t*t-p*(1-p)**2*w-v)
                return penalty + (credit*p*p*t*t if left >= Q(".6") else 0)
            bounds.append(bernstein(value, left, right, 6))
    assert min(bounds) > Q(".00025")
    print("PSD bound, format, minimum times 10^6, multiplier, multiplier at 1",
          j, int(min(bounds)*10**6), float(norm1*factor), float(phi(info)[1]*factor))


def projected_chains():
    checked = 0
    for r in range(5, 10):
        x = Q(1, r)
        for a, b in product(range(r), repeat=2):
            first, second = [0]*r, [0]*r
            tv = 0
            for c, d in product(range(r), repeat=2):
                # Keep one group. A changed group draws uniformly off its diagonal.
                ca, db = Q(int(a != c), r-1), Q(int(b != d), r-1)
                p = x*((a == c)*db+(b == d)*ca+(r-2)*ca*db)
                assert p == x*x-((a == c)-x)*((b == d)-x)/(r-1)**2
                first[c] += p
                second[d] += p
                tv += abs(p-x*x)/2
                checked += 1
            assert first == second == [x]*r and tv == 2*x*x
        # Variance of a unit-mass kept group, and the least moved variation.
        defect = r*(r-1)*tv
        assert x*(1-x) == defect/(2*r)
        for i in range(13):
            t = Q(i, 12)
            binary = (t*t+(1-t)**2)*x-x*x
            direct = 2*x-4*x*x
            assert binary >= Q(r-2, 2*r*r) and direct == Q(2*(r-2), r*r)
        for s in range(1, r+1):
            z = Q(-1, r-1)
            val = Q(s, r)*z**(s-1)+(1-Q(s, r))*z**s
            assert val == (1-s)*z**s and abs(val) <= Q(1, 16)
    print("Projected transition entries", checked)
    assert checked == 14979
    for d in range(1, 181):
        for h in range(1, d+1):
            k, n = divmod(d, h)
            squares = n*(k+1)**2+(h-n)*k*k
            assert 0 <= squares-Q(d*d, h) <= Q(h, 4)


def zero_defect():
    # All distinct nonzero binary linear forms. Any two are independent.
    from collections import Counter
    for width in range(2, 6):
        k = 1 << width
        columns = [[(seed & v).bit_count() % 2 for seed in range(k)]
                   for v in range(1, k)]
        assert len(set(zip(*columns))) == k
        for i in range(k-1):
            assert sum(columns[i]) == k//2
            for j in range(i):
                assert set(Counter(zip(columns[i], columns[j])).values()) == {k//4}
    # Third shift determined by the first two, yet each projected pair is uniform.
    triples = [(x, y, (2*x-y) % 5) for x, y in product(range(5), repeat=2)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert len({(row[i], row[j]) for row in triples}) == 25


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for j in range(3):
        upper(j)
        lower(j)
        positive_transition(j)
    finite()
    projected_chains()
    zero_defect()
