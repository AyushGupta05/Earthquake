"""Exact checks of Appendix N on finite signs, permutations and histories."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, factorial, prod

SIGNS = (-1, 1)


def cells(a, b, s):
    return {(x, y): (1+x*a+y*b+x*y*s)/4 for x, y in product(SIGNS, repeat=2)}


def vector_law(m, a, b, s, matching):
    """Joint sign array with matched pair law (a,b,s) and independent singles."""
    p = cells(a, b, s)
    assert min(p.values()) >= 0 and sum(p.values()) == 1
    rows = set(range(m)) - {i for i, _ in matching}
    cols = set(range(m)) - {j for _, j in matching}
    for x, y in product(product(SIGNS, repeat=m), repeat=2):
        mass = prod(p[x[i], y[j]] for i, j in matching)
        mass *= prod((1+x[i]*a)/2 for i in rows)*prod((1+y[j]*b)/2 for j in cols)
        yield (x, y), mass


def moments():
    # Every pair of partial truth and release matchings. The overlap counted
    # by this identity is on both endpoint sets, including crossed links.
    m = 3
    family = [list(zip(I, J)) for t in range(m+1)
              for I in combinations(range(m), t) for J in permutations(range(m), t)]
    assert len(family) == 34
    count = 0
    for a, b in [(Q(0), Q(0)), (Q(0), Q(1, 2)), (Q(-1, 2), Q(0)),
                 (Q(1, 4), Q(1, 2))]:
        for s, M in product([Q(-1, 4), Q(1, 4)], family):
            masses = dict(vector_law(m, a, b, s, M))
            assert sum(masses.values()) == 1
            for J in family:
                observed = sum(mass*prod(x[i]*y[j] for i, j in J)
                               for (x, y), mass in masses.items())
                rows, cols = {i for i, _ in J}, {j for _, j in J}
                d = sum(i in rows and j in cols for i, j in M)
                assert observed == s**d*(a*b)**(len(J)-d)
                count += 1
    print("Endpoint-product moments", count)


def variance():
    count = 0
    for i, j, k in product(range(-5, 6), repeat=3):
        a, b, s = Q(i, 5), Q(j, 5), Q(k, 5)
        P = cells(a, b, s)
        if min(P.values()) < 0:
            continue
        assert sum(abs(P[xy]-q) for xy, q in cells(a, b, a*b).items()) == abs(s-a*b)
        mean = v = 0
        for x, y, z in product(SIGNS, repeat=3):
            p = P[x, y]*(1+a*z)/2
            val = x*y-b*(x-z)/4
            mean += p*val
            v += p*(val-s)**2
        assert mean == s
        assert v == 1-s*s/2-3*b*b/8-(a*b-2*s)**2/8
        count += 1
    print("Feasible marginal triples", count)


def blocks():
    a = Q(1, 3)
    cases = 0
    for m, s in product(range(1, 5), [Q(-1, 4), Q(1, 4)]):
        null = dict(vector_law(m, a, a, s, []))
        swap = Counter()
        for p in permutations(range(m)):
            swap.update(dict(vector_law(m, a, a, s, list(enumerate(p)))))
        ratio = (s-a*a)/(1-a*a)
        chi = sum((value/factorial(m)-null[k])**2/null[k] for k, value in swap.items())
        assert chi == sum(ratio**(2*j) for j in range(1, m+1))

        P, B = cells(a, a, s), cells(a, a, a*a)
        D = sum((B[k]-v)**2/v for k, v in P.items())
        for r in range(1, m+1):
            F2 = FF = FF2 = 0
            u = Q(r, m)
            for pair in product(P, repeat=m):
                law = prod(P[k] for k in pair)
                L = [B[k]/P[k] for k in pair]
                F = sum(prod(c) for c in combinations(L, r))/comb(m, r)
                H = prod(1+u*(v-1) for v in L)
                F2 += law*F*F
                FF += law*F*H
                FF2 += law*H*H
            assert F2 <= FF == (1+u*D)**r
            assert FF2 == (1+u*u*D)**m
            assert F2-2*FF+FF2 >= 0
            cases += 1
    print("Hidden block comparisons", cases)


def pool_constant():
    # All m >= 1,000,000, including odd m. Decimal strings denote rationals.
    from verify_few import root, risk
    a = Q(3, 8)
    p = a*a
    rho, H, I = Q(".165"), Q("1.57"), Q("1.65")
    eta, m, frac = Q(".001"), 10**6, Q(".499999")
    assert (p+eta)/(1-p) < rho and (1-a)**2/(1-2*a-eta) < H
    assert (1+a)**2/(1+2*a-eta) < H and (1-p)/(1-eta) < H
    assert (Q(1, 2)-Q(1, 2*m)) > frac
    assert 13*eta/frac < Q(".02601")
    assert eta+3*Q(".02601")*(p+eta) < Q(".013")
    for w in [-eta, Q(".013"), p]:
        assert (1/(1-2*a+w)+1/(1+2*a+w)+2/(1-w))/4 < I
    assert 1-(13-eta)*p/2 < Q(".087")
    assert 13*(p+5*eta)*(1-frac)/(2*frac) < Q(".947")
    assert 13*(p+5*eta)/2 < 1
    b = Q(3*13, 500)
    t2 = I*(Q(".087")**2+Q(".947")**2*b/(2*(1-b)))
    assert t2 < Q(".275")**2

    def mix(cost):
        y = Q("2.72")*cost
        assert 0 <= y < 1
        return y/(2*root(1-y)[0])

    allowances = list(map(Q, ("0", ".0093", ".0201", ".0326")))
    for j in (1, 2, 3):
        z = Q(".02601")*j
        one = rho*(2*H*z/(1-z)+root(2*H/(m*frac*(1-z)))[1])
        top = rho*(2*H*z/(1-z)+root(2*H*z/(1-z))[1])
        assert top < 1
        D = I*Q(".142")**2
        error = one/(2*(1-top)**2)+mix(D*z*(1-z))+mix(D*z*z/4)
        assert error < allowances[j]
    tv = (1+3*Q(".275")+2*sum(allowances)-allowances[3])/4
    assert tv == Q(".4791") and (1-tv)/2 > Q(".26")
    print("All margins: wrong-choice probability above", (1-tv)/2)
    assert 1-2*risk(Q(1, 2))[1] > Q(".52")
    assert Q(10, 2000)/p < Q(".036")
    assert I*Q(".036")/(2*(1-Q(".036"))) < Q(".18")**2
    assert (1-Q(".38"))/2 > risk(Q(1, 2))[1]


def hidden_pool():
    # Enumerate every location, permutation and array on up to five rows.
    # Use mild correlation so (H) is applicable even in these tiny dimensions.
    from verify_few import root
    a = Q(1, 8)
    p = a*a
    count = 0
    for m in range(2, 6):
        for s in (Q(0), 2*p):
            P, B = cells(a, a, s), cells(a, a, p)
            H, rho = max(B[k]/P[k] for k in B), abs((s-p)/(1-p))
            for k in range(1, m):
                actual = Counter()
                hidden = Counter()
                for subset in combinations(range(m), k):
                    rest = [(i, i) for i in range(m) if i not in subset]
                    hidden.update(dict(vector_law(m, a, a, s, rest)))
                    for perm in permutations(subset):
                        links = rest+list(zip(subset, perm))
                        actual.update(dict(vector_law(m, a, a, s, links)))
                tv = sum(abs(v-actual[j]/factorial(k)) for j, v in hidden.items())
                tv /= 2*comb(m, k)
                A = lambda i: rho*(2*H*k/(m-k)+root(2*i*H/(m-k))[1])
                assert A(k) < 1 and 0 < tv <= A(1)/(2*(1-A(k))**2)
                count += 1
    print("Permutation versus independent replacements", count)


def nested_laws():
    """Unequal margins, balanced labels, zero-draw ambiguity, and pool constants."""
    from verify_few import root
    b = Q(1, 4)
    eta = Q(1, 200)
    cases = 0
    for m, sign, balance in product(range(1, 5), SIGNS, (False, True)):
        mean = Q(0) if balance else b
        u = -mean+2*sign*eta
        P = cells(Q(0), mean, u)
        assert min(P.values()) >= Q(49, 400)
        assert sum(y*v for (x, y), v in P.items() if x == 1) == sign*eta
        null = dict(vector_law(m, Q(0), mean, u, []))
        swap = Counter()
        for perm in permutations(range(m)):
            swap.update(dict(vector_law(m, Q(0), mean, u, list(enumerate(perm)))))
        rho2 = u*u/(1-mean*mean)
        chi = sum((v/factorial(m)-null[k])**2/null[k] for k, v in swap.items())
        assert chi == sum(rho2**j for j in range(1, m+1))
        cases += 1
    for d, step, j in product([50, 51], [1, 2, 5], range(5)):
        vp = step*(b+(2*j+1)*2*eta)/(4*eta*d)
        for q in (Q(1), Q(1, 2), Q(0)):
            plus = (-b+2*eta)*(1-q*j*step/d)
            minus = (-b-2*eta)*(1-q*(j+1)*step/d)
            assert plus-minus == 4*eta*(1-q*vp)
    z = Q(96, 10000)
    assert 1/Q(".49") < 3
    assert Q(1, 6)+2*root(3*z/(2*(1-z)))[1] < Q(".42")
    print("Nested classifier likelihoods", cases)


def balance_scale():
    """Interval bounds for the continuous imbalance theorem, exact constants."""
    from verify_few import ex, root, pi0, phi, risk
    p, m = Q(9, 64), 10_000
    assert 1+(p+Q(".001"))/Q(".249") < Q("1.57")
    assert (p+Q(".001"))/(1-p) < Q(".165")
    # Exp(1/2) via a lower bound on exp(-1/2).
    assert (1/ex(-Q(1, 2), 15)-1)/4 < Q(".403")**2
    assert Q(".247943")+Q(".403")*Q(".0051") < Q(".25")
    assert Q(".248048")+Q(".403")*Q(".0048") < Q(".25")
    assert Q(".2451")+Q(".403")*Q(".012") < Q(".25")
    # Second difference estimate on the fair-tie majority probability.
    k = m//2
    assert 4/(Q(".98")*pi0)+2*k/ex(Q(".019")*k, 12) < Q("1.31")
    assert Q(".81")/root(Q(2))[0]+Q("1.31")/200 < Q(".58")
    assert phi(1)[0]/2 > Q(".12")
    assert Q(4, 5)**4 < Q(".41")
    assert 1/ex(Q(30, 29), 7) < Q(".36")
    limit = Q("3.1")/m+Q(".58")*Q(".41")*Q(".36")/10
    assert limit < Q(".009") and risk(Q(1, 2))[1]+Q("1.1")/m < Q(".24")
    print("At t >= 5(1+L), c=1, m >= 10000, shortfall below", limit)


def vote_differences():
    """The exact local costs for a diagonal insertion and a crossing erasure."""
    count = 0
    for k, mean in product(range(1, 10), [Q(-1, 5), Q(0), Q(1, 7)]):
        p = (1+mean)/2
        masses = [comb(k, j)*p**j*(1-p)**(k-j) for j in range(k+1)]
        m0 = max(masses)
        m1 = max(abs(x-y) for x, y in zip([0]+masses, masses+[0]))
        loss = {}
        for z in range(-k-6, k+7):
            loss[z] = sum(v*((z+2*j-k < 0)+Q(z+2*j-k == 0, 2))
                          for j, v in enumerate(masses))
        for u, v, z in product(SIGNS, SIGNS, range(-k-3, k+4)):
            cross = sum(x*y*loss[z+u*x+v*y] for x, y in product(SIGNS, repeat=2))
            diag = sum(x*y*loss[z+x*y] for x, y in product(SIGNS, repeat=2))
            assert abs(cross) <= m1 and abs(diag) <= 2*m0
            count += 1
    print("Lattice vote differences", count)


def prediction_risks():
    """All binary rules on the two inputs, including the two constant outputs."""
    for theta, gu, gv in product(SIGNS, repeat=3):
        eta = Q(1, 5000)
        mean = Q(1, 6)
        law = cells(Q(0), mean, -mean+2*theta*eta)

        def risk(model, u, v):
            return sum(p for (x, y), p in model.items() if (u if x > 0 else v) != y)

        best = min(risk(law, 1, 1), risk(law, -1, 1))
        assert best == risk(law, theta, 1)
        assert risk(law, gu, gv)-best == (
            eta*(gu != theta)+(mean-theta*eta)*(gv != 1))
        fair = cells(Q(0), Q(0), theta*eta)
        excess = risk(fair, gu, gv)-(1-eta)/2
        assert excess == eta*Q((gu != theta)+(-gv != theta), 2)
        # Earlier lower-bound family for selection. Both lose to a constant.
        model = cells(Q(3, 8), Q(3, 8), theta*eta)
        assert risk(model, 1, 1) == Q(5, 16) < risk(model, theta, -theta)
        assert risk(model, theta, -theta) == (1-eta)/2
    print("All deterministic two-point prediction risks verified")


def prediction_constants():
    """Universal inequalities on the finite prediction bounds, Appendix N."""
    from verify_few import ex, root, risk
    m, b, eta = 25_000_000, Q(1, 6), Q(1, 5000)
    H, rho, I = Q("1.26"), Q(".17"), Q("1.07")
    end = b+2*eta
    assert end < Q(".168") and 1+end/(1-b-end) < H
    assert end**2 < rho**2*(1-b*b)
    for u in (end, -end):
        assert sum(1/(1+b*y+u*x*y) for x, y in product(SIGNS, repeat=2))/4 < I
    frac = Q(".499999")
    assert Q(m-1, 2*m) > frac
    assert 24*eta/frac < Q(".00961")
    assert 1-(24-eta)*b/4 < Q(".012")
    assert 6*(b+10*eta)-1 <= Q(".012")
    assert 6*(b+10*eta)*(1-frac)/frac < Q("1.013")
    v = Q(24*3, 2500)
    assert v == Q(".0288")
    assert 4*I*(Q(".012")**2+Q("1.013")**2*v/(2*(1-v))) < Q(".257")**2
    z = Q(".02883")
    assert rho*(2*H*z/(1-z)+root(2*H/(12499999*(1-z)))[1]) < Q(".013")
    assert rho*(2*H*z/(1-z)+root(2*H*z/(1-z))[1]) < Q(".06")
    cost = Q(".013")/(2*Q(".94")**2)
    for arg in [z, z*z/4]:
        y = Q("2.72")*I*Q(".168")**2*arg
        assert 0 < y < 1
        cost += y/(2*root(1-y)[0])
    assert cost < Q(".01")
    tv = (1+3*(Q(".257")+2*cost))/4
    assert (1-tv)/2 > Q(".271125")
    # H=5 in the finite label switch. Taylor polynomials bound exp(x) below.
    rare = 1/ex(Q(25, 2), 28)
    assert rare/2+1/(2*ex(Q(8), 23)) < Q(".0002")
    assert rare*Q(3, 2) < Q(".00001")
    assert Q(1, 544)-2*rare > Q(1, 600)
    assert risk(Q(1, 2))[1]+Q("1.1")/10000+Q(".0092") < Q(".25")
    print("Agreement lower bound above 0.271125 and complement upper below 0.25")


def bias_cancellation():
    """Independent polynomial and rounding checks for both binary decoders."""
    from choice import _level_weights
    count = 0
    for K, t in [(1, 9), (1, 16), (1, 31), (2, 64), (3, 127), (5, 256)]:
        m = t*100+1
        D = [Q(0)]+[Q(comb(t-1, i-1), 2**(t-i)) for i in range(1, t+1)]
        G = 384*t*m**3
        for calibrated in (True, False):
            w, d = _level_weights(t, m, K, calibrated)
            assert w[0] == d[0] == d[-1] == 0 and w[-1] == 1
            if calibrated:
                assert d[t-2] <= K/D[t-2] < d[t-2]+Q(1, G)
                if t == 9:
                    assert w[1] > 0
            for i in range(1, t+1):
                assert 0 <= d[i] <= w[i] <= 1
                if calibrated:
                    assert D[i]*w[i] == D[i]*d[i]+D[i-1]*d[i-1]
                    if i < t-2:
                        r = 4*K*D[i+1]*d[i+1]**2/D[i]
                        assert d[i] <= r < d[i]+Q(1, G)
                if i < t:
                    assert K*D[i+1]*w[i+1]**2 <= D[i]*(w[i]+Q(1, G))
            for p in map(Q, ("0", ".00001", ".01", ".25", ".50", ".87", ".999", "1")):
                prob = [D[i]*p**i*(1-p)**(t-i) for i in range(t+1)]
                assert sum(prob) <= p
                W = sum(x*y for x, y in zip(w, prob))
                U = p*W
                F = (1-p)*W
                V = (1-p)*sum(x*x*y for x, y in zip(w, prob))
                assert V-U/K <= p*(D[1]*w[1]**2+Q(1, K*G))
                if calibrated:
                    assert F == sum(x*y for x, y in zip(d, prob))
                else:
                    assert 0 <= V-U/K-D[1]*w[1]**2*p*(1-p)**t+p**(t+1)/K <= p/(K*G)
                count += 1
    print("Rounded binary vote and calibration checks", count)


def histories():
    # Each sample chooses zero, one, or two positions of a hidden pool.
    # Check posterior symmetry and each effective contamination marginal.
    count = 0
    for m in range(4, 8):
        d = m//2
        posterior = {}
        for C in combinations(range(m), d):
            sets = [s for i in range(3) for s in combinations(C, i)]
            for A, B in product(sets, repeat=2):
                posterior.setdefault((A, B), Counter())[C] += Q(
                    1, 9*comb(d, len(A))*comb(d, len(B)))
        for (A, B), weights in posterior.items():
            seen = set(A) | set(B)
            s = len(seen)
            assert len(weights) == comb(m-s, d-s)
            assert len(set(weights.values())) == 1
            for i in range(m):
                actual = Q(sum(i in C for C in weights), len(weights))
                assert actual == (1 if i in seen else Q(d-s, m-s))
            count += 1
    print("Sample histories with explicit posterior", count)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    moments()
    variance()
    blocks()
    hidden_pool()
    histories()
    pool_constant()
    nested_laws()
    balance_scale()
    vote_differences()
    prediction_risks()
    prediction_constants()
    bias_cancellation()
