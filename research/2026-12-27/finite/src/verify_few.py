"""Deterministic checks of Appendix M, using only integer and rational arithmetic.

Computed probabilities are bounded before converting to decimal for display.
No empirical data or random sampling. Run without -O.
"""
from fractions import Fraction as Q
from itertools import permutations, product
from math import comb, factorial, isqrt


def root(x):
    """Enclose the square root of a nonnegative rational."""
    h = 10**20
    a = isqrt(int(x*h*h))
    return Q(a, h), Q(a+1, h)


def atan(x, degree):
    return sum((-1)**j*x**(2*j+1)/(2*j+1) for j in range(degree+1))


# Machin formula with alternating bounds, then the normalizing factor.
pi0 = 16*atan(Q(1, 5), 17)-4*atan(Q(1, 239), 4)
pi1 = 16*atan(Q(1, 5), 18)-4*atan(Q(1, 239), 5)
assert Q("3.14159") < pi0 < pi1 < Q("3.14160")
norm0, norm1 = root(1/(2*pi1))[0], root(1/(2*pi0))[1]


def ex(x, n):
    return sum(x**j/factorial(j) for j in range(n+1))


def phi(square):
    """Two bounds on the normal density evaluated at sqrt(square)."""
    assert 0 <= square <= 1
    return norm0*ex(-square/2, 15), norm1*ex(-square/2, 16)


def risk(square):
    """Enclose Phi(-sqrt(square))."""
    def integral(x, n):
        return sum((-x*x/2)**j*x/(factorial(j)*(2*j+1)) for j in range(n+1))
    a, b = root(square)
    return Q(1, 2)-norm1*integral(b, 16), Q(1, 2)-norm0*integral(a, 15)


def fourier():
    r, c, d = Q(".9999"), Q(".49"), Q(".2")
    assert r*(1-d*d/6)**2/2 > c and d*d*c > Q(".019")
    assert (Q(1, 3)-Q(2, 45)*d*d) > Q(".33")
    assert max(Q(1, 6), Q(1)/Q("3.84")-r*Q(".33")/2) < Q(".17")
    assert 1/(3*Q(".96")) < Q(".35")
    assert (Q(".17")/(2*c*c)+1/(12*c))/pi0 < Q(".17")
    assert Q(".35")/(4*root(pi0*c**3)[0]) < Q(".15")
    assert pi1/(6*c*(pi0-d)**2) < Q(".124")
    # n exp(-b n) decreases throughout n >= 2500.
    n = 2500
    assert n*(1/(pi0*d)+1/(pi0*d*d*r*n))/Q("2.7")**47 < Q(".006")
    assert 1/root(c*pi0)[0]+root(Q(1000))[1]/Q("2.7")**19 < Q(".81")
    assert phi(Q(1))[1] < Q(".242")
    assert Q(".242")/r < Q(".243") and Q(".121")/r < Q(".122")
    for a, cost in [(2, Q("1.1")), (4, 2)]:
        err = a*Q(".30")+Q(".15")*root(Q(a))[1]+Q(".243")
        assert err+(Q(".122") if a == 4 else 0) < cost


def threshold():
    m = 10000
    c0, c1 = risk(Q(1, 2))
    d0, d1 = phi(Q(1, 2))
    w0, w1 = root(Q(1, 2))
    # One draw and the clean comparison.
    assert risk(Q(m+1, 2*m)**2)[0]-Q(2, m)-root(6*Q(1, m))[1]/2 > Q(".29")
    assert risk(Q(2501, m))[0]-Q(2, m)-Q(".0094") > Q(".29")
    square = Q(".52")**2/Q(".6")
    zstar = root(square)[1]
    f0, f1 = risk(square)
    l0, l1 = phi(square)
    assert f1+l1*(zstar-Q(".6")) < Q(".29")
    # Slope and inequalities for (A2).
    x = Q(".08")
    z = 1/(2+4*x)
    slope = 2*root(z)[0]**3*phi(z)[0]
    slope_hi = 2*root(z)[1]**3*phi(z)[1]
    assert Q(".4")/(Q("2.4")*root(Q(".6")**3)[0]) < Q(".359")
    assert phi(Q(49, 72))[1] < Q(".284")
    assert slope*Q(7, 12) > Q(".106") > Q(".359")*Q(".284")
    assert risk(z)[0]-(x+Q(".45"))*slope_hi-risk(Q(1))[1] > Q(".000617")
    p = Q(29, 152)
    K = (Q(".04")+Q(".58")*p-Q("1.52")*p*p)/2
    assert K == Q(1449, 30400) and p*Q("3.04") == Q(".58")
    excess = risk(z)[1]+(K-x)*slope-c0
    assert excess < Q(".010106") < Q(".0326")*d0
    binary = c1+Q(".010106")+Q("1.1")/m
    assert binary < Q(".24997")
    # Residual likelihood and (C2).
    rho = Q(1, m)
    # e^(rho/2) <= 1/(1-rho/2), e < 3
    chi = (1+3*rho+18*rho*rho)/(1-rho/2)-1
    assert chi < Q("3.51")/m and root(chi)[1]/2 < Q(".0094")
    for z, A, g, cap, slack in [
            (".36", "2.25", ".33", "8.84", ".00927"),
            (".60", "1.35", ".52", "4.15", ".000532")]:
        z, A, g = map(Q, (z, A, g))
        assert z*z*m >= 1000 and A*z >= Q(".81")
        assert ex(2*Q(99, 101)*z, 12) > (1+g)/(1-g)
        assert Q("3.51")*(1+A)/(4*g)+A*g/4 < Q(cap)
        assert risk(z*z)[0]-f1-l1*(zstar-z) > Q(slack)
    assert Q(".00927") > root(Q("3.51")/m)[1]/2-Q("4.15")/m
    assert root(Q("3.51")*m)[0]/4 > Q("4.15")
    assert Q(".000532") > (Q("10.84")-Q("6.15"))/m
    assert Q(".275")*root(Q(32))[1] < Q("1.56")
    # The at most nine leftover rows and the variance of b.
    assert Q(".184")+Q(".096")*Q(9, m) < Q(".4")*root(Q(".6")**3)[0]
    assert l1*(Q(".4")*9+Q("1.56")*Q(".4")/2)+Q("6.15") < Q("7.4")
    h = Q(".52")/root(Q(".6"))[0]
    assert w0-h > Q(".0357")
    assert Q(".2510092674") < f0 < f1 < Q(".2510092675")
    plain = f0-Q("7.4")/m
    assert plain > Q(".2502692")
    third = c1+1/(108*root(pi0)[0])+Q("1.1")/m
    assert plain > Q(".2502") and third < Q(".2451")
    print("Outward rounding for m >= 10000 at c=1")
    for name, v, up in [("binary, two, upper", binary, True),
                        ("plain, two, lower", plain, False),
                        ("plain, three, upper", third, True)]:
        micro = -((-v*10**8)//1) if up else (v*10**8)//1
        print(name, "0.%08d" % micro)


def all_fixed():
    # Constants for 3 and 4 draws and decreasing upper envelope thereafter.
    assert Q(".08")/root(Q(15))[0] < Q(1, 45)
    assert Q(256, 54675) < Q(1, 135)
    assert 3*Q(6, 7)**3/20 < Q(1, 5)
    assert Q(10, 9)+root(Q(10, 9))[1]*Q(28, 27) < Q("2.21")
    assert (Q(2, 3)-Q(4, 9*18))/Q("2.21") > Q(13, 45)
    # Sum the Bernoulli hit laws independently of the simplified formulas.
    cases = 0
    for t in range(2, 16):
        b = Q(1, max(5, t))
        a = Q(19, 10) if t == 2 else Q(3, 2)
        for i in range(101):
            p = Q(i, 100)
            mean = 0
            for j in range(t-1, t+1):
                w = b if j < t else 1
                keep = Q(j, t) if t == 2 else 1
                mean += (keep*comb(t, j)*p**j*(1-p)**(t-j)*
                         (w*w-a*w*p))
            if t == 2:
                check = p*(Q(".04")+Q(".58")*p-Q("1.52")*p*p)
            else:
                check = p**(t-1)*(p*(1-a*p)+t*(1-p)*(b*b-a*b*p))
                assert mean <= p*Q(1, 5*3**(t-1))
            assert mean == check
            if t >= 5:
                assert mean == p**(t-1)*((1-p)/t-p/2)
            cases += 1
    print("Edge-law evaluations", cases)


def orientations():
    # Check Bayes row maxima, unresolved frequencies and the signal envelope.
    from collections import Counter, defaultdict
    cases = 0
    for r, t in [(5, 2), (3, 3), (3, 4)]:
        votes = defaultdict(Counter)
        for h, fixed in product(range(2), range(r)):
            for seq in product(range(r), repeat=t+1):
                obs = tuple((fixed, j) if h else (j, fixed) for j in seq[:t])
                votes[obs][(fixed, seq[-1]) if h else (seq[-1], fixed)] += 1
        unresolved = 0
        for obs, actual in votes.items():
            count = sum(actual.values())
            ambiguous = len(set(obs)) == 1
            unresolved += count*ambiguous
            best = []
            for i in (0, 1):
                masses = [sum(n for row, n in actual.items() if row[i] == j)
                          for j in range(r)]
                best.append(Q(max(masses), count))
            assert sorted(best) == ([Q(r+1, 2*r)]*2 if ambiguous else [Q(1, r), 1])
        assert unresolved == 2*r**3
        for groups in range(1, 13):
            for u, rem in product(range(groups+1), range(2*r)):
                m = 2*r*groups+rem
                a, b = Q(m+rem, 2*m), Q(u*r, m)
                best = ([1]*(rem+(groups-u)*r)+[Q(r+1, 2*r)]*(2*u*r)
                        + [Q(1, r)]*((groups-u)*r))
                bound = (a+b/r)**2/(a+b)
                total = 0
                for n, p in enumerate(best, start=1):
                    total += p
                    assert total**2 <= n*m*bound
                    cases += 1
    print("Plain-file quota checks", cases)


def residual_orbits():
    # At fixed s the remaining x paired slots have no diagonal links.
    # Enumerate all full residual routing orbits up to six free rows.
    cases = 0
    for d in range(7):
        for x in range(d+1):
            todo = {p for p in permutations(range(d))
                    if all(p[i] != i for i in range(x))}
            while todo:
                p = min(todo)
                orbit = set()
                for a in permutations(range(x)):
                    for u in permutations(range(x, d)):
                        for v in permutations(range(x, d)):
                            left, right = a+u, a+v
                            q = [None]*d
                            for i, j in enumerate(p):
                                q[left[i]] = right[j]
                            orbit.add(tuple(q))
                assert orbit <= todo
                todo -= orbit
                hits = [sum(i == j for i, j in zip(p, q)) for q in orbit]
                assert sum(hits) <= 3*len(orbit)
                assert sum(h*(h-1) for h in hits) <= 4*sum(hits)
                cases += 1
    print("Full residual shuffle orbits", cases)


def agreement_blocks():
    """Check the block prior with three singleton groups and three clean rows.

    Condition on the first matching being identity, revealing no clean
    identities. Group relabelings have a common multiplicity and cancel.
    """
    from collections import Counter, defaultdict
    from itertools import combinations
    groups, size = 3, 6
    shifts = list(permutations(range(groups)))
    for t in (4, 5, 6):
        n = a = b = 0
        same = defaultdict(Counter)
        for rows in combinations(range(size), groups):
            choices = []
            for routing in shifts:
                x = list(range(size))
                for i, j in enumerate(routing):
                    x[rows[i]] = rows[j]
                choices.append(tuple(x))
            for rest in product(choices, repeat=t-1):
                agreement = {i: 1+sum(r[i] == i for r in rest) for i in rows}
                hits = [i for i in rows if agreement[i] == t]
                # A near-agreement can omit the first sample.
                misses = [i for i in rows if agreement[i] == t-1 or
                          (agreement[i] == 1 and len({r[i] for r in rest}) == 1)]
                n += 1
                a += len(hits)
                b += len(misses)
                if len(hits) == 1 and not misses:
                    same[rest][hits[0]] += 1
        assert Q(a, n) == Q(groups**2, groups**t)
        assert Q(b, n) == Q(groups**2*t*(groups-1), groups**t)
        for obs, dist in same.items():
            common = {i for i in range(size) if all(r[i] == i for r in obs)}
            assert set(dist) == common and len(dist) == 4
            assert len(set(dist.values())) == 1
        assert len(same) == {4: 45, 5: 150, 6: 375}[t]
        print("Agreement prior at", t, "draws,", n, "cases,", len(same),
              "distinct single-consensus histories")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    fourier()
    threshold()
    all_fixed()
    orientations()
    residual_orbits()
    agreement_blocks()
