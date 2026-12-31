"""Exact certificates for two draws with a possible copy.

All algebra and comparisons are rational, including the Taylor bound on
the exponential. A terminal parameter box proves simultaneous inequalities
over its continuum, not just at the sampled reciprocal support sizes.
"""
from fractions import Fraction as Q
from math import comb, factorial, isqrt

# Represent a polynomial by its ordinary coefficients in increasing order.
# Rescale to a supplied interval and certify positivity in Bernstein form.


def product(p, q):
    out = [Q(0)]*(len(p)+len(q)-1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i+j] += a*b
    return out


def lin(*args):
    out = [Q(0)]*max(len(p) for _, p in args)
    for a, p in args:
        for i, b in enumerate(p):
            out[i] += a*b
    return out


def bounds(poly, lo, hi):
    """Bernstein coefficients on [lo,hi], same degree as len(poly)-1."""
    n = len(poly)-1
    assert lo <= hi
    powers = [(hi-lo)**j*sum(comb(i, j)*poly[i]*lo**(i-j)
                            for i in range(j, n+1))/comb(n, j)
              for j in range(n+1)]
    return [sum(comb(i, j)*powers[j] for j in range(i+1)) for i in range(n+1)]


def positive(poly, lo, hi, depth=4):
    def check(b, left):
        if min(b) > 0:
            return True
        if not left or min(b[0], b[-1]) <= 0:
            return False
        a, d = [b[0]], [b[-1]]
        while len(b) > 1:
            b = [(x+y)/2 for x, y in zip(b, b[1:])]
            a.append(b[0])
            d.append(b[-1])
        return check(a, left-1) and check(d[::-1], left-1)
    return check(bounds(poly, lo, hi), depth)


def root_lo(x):
    scale = 10**10
    return Q(isqrt(x.numerator*scale**2//x.denominator), scale)


def prove(j, al, a, x, xu):
    """Prove the inequalities on al <= 1/n <= a, x <= x* <= xu."""
    # For a box extending all the way to zero, 1/n can be arbitrarily small.
    el, e = al/(1+al), a/(1+a)
    d, dl = a+e, al+el
    gap = (a-e)**2/4
    vl, vu = x*x, min(xu*xu+gap, d*xu-al*el)
    assert 0 <= x <= xu <= Q(1,5)
    assert 0 <= vl <= vu
    bl = j*max(0, x-vu)*(1+x)/((1-x)*(1+vu))
    b = j*(xu-vl)*(1+xu)/((1-xu)*(1+vl))
    ul, u = bl*bl/max(1, j), b*b/max(1, j)
    g, gl = 1-bl, 1-b
    D = (1+u)/(1-u)+xu
    Dl = (1+ul)/(1-ul)+x
    Nl, N = 1+bl*x+gl*vl, 1+b*xu+g*vu
    Cl, C = bl+gl*dl, b+g*d
    lmb = N/(2*Dl)-Cl
    k, l = Q('.145'), Q('.145')
    h, hl = Q('.29')-Q('.11')*x, Q('.29')-Q('.11')*xu
    ke = k-Q('.182')*max(lmb, 0)
    if not (b <= Q('.265') and u <= Q('.036') and N <= Q('1.048')
            and b+g*xu-(Nl-1) <= Q('.32')):
        return 'basic'
    # K above the exponential prefactor of the second derivative.
    K = Q('.276')-Q('.18')*x+Q('.15')*x*x
    Kl = Q('.276')-Q('.18')*xu+Q('.15')*xu*xu
    squared = 2*(1+x+ul*(1-xu))
    z = N*N/squared-1
    if not (-1 < z < 0 and
            4*Kl**2*squared > sum(z**i/factorial(i) for i in range(7))):
        return 'exponential'
    # Endpoints of the two tau ranges, rounded outwards.
    low = root_lo(1-xu/Dl)
    high = root_lo(1+(1-x)/Dl)+Q(1, 10**10)
    middle = 1-Q('.43')*(N-1)
    ap = [-K*N*N, Nl, Nl/2-k*D*D, -2*k*D*D, -k*D*D]
    bp = [2*K*N,-1,l*D,l*D]
    bm = [2*Kl*Nl,-1,l*Dl,l*Dl]
    cp = [-K,0,hl]
    if not (positive(lin((1, ap),(-Q('.427'),[1])),low,Q(1))
            and positive(lin((1,bm),(Q('.166'),[1])),low,Q(1))
            and positive(lin((-1,bp),(-Q('.105'),[1])),low,Q(1))
            and positive(lin((1,cp),(Q('.29'),[1,-1])),low,Q(1))):
        return 'below one'
    if not (positive(ap,middle,high)
            and all(positive(lin((4, product(ap,cp)),(-1,product(p,p))),middle,high)
                    for p in (bp,bm))):
        return 'determinant'

    # Two square completions. We allow upper bounds, enlarging Cv if necessary.
    F = ke-l*C-h*C*C
    T = 2*ke-l*(b+2*g*d)-h*(2*b*b+4*b*g*d+3*g*g*d*d)
    if min(F,T) <= 0:
        return 'square'
    cm = g*g*(h+(l+2*C*h)**2/(4*F))
    cv = max(cm,g*g*(3*h+(2*l+4*b*h+6*h*g*d)**2/(4*T)))
    if cv > Q('5.2'):
        return 'squares'
    # All coefficients in these two quadratics are upper bounds.
    wp = [-ke+h*b*b, l*g+2*h*b*g+h*g*g, 2*h*g*g]
    wm = [-ke+h*b*b, l*g+2*h*b*g, 3*h*g*g]
    p0, p1 = Q('.08')+Q('.78')*al, Q('.08')+Q('.78')*a
    if sum(w*p1**i for i,w in enumerate(wp)) >= 0:
        return 'small'
    dp = [a*e,-d,Q(1)]
    du = [al*el,-dl,Q(1)]
    if p0 <= a or p0*(p0-a)*(p0-e) <= gap:
        return 'pay'
    base = lin((gl,[-gap]+dp), (-cv,product([0,1,-1],product(du,du))),
               (-2*gap*cv,[0]+du), (-cm,product([0]+du,[0]+du)))
    for w in ([0],wp,lin((1,wp),(1,wm))):
        poly=lin((1,base),(-1,product([0,0,1,-2,1],w)))
        if not positive(poly,p0,Q(1)):
            return 'large'
    return None


def run():
    for j in range(3):
        end = [Q('.2'),Q('.15481'),Q('.1194')][j]
        nmin = (5,6,8)[j]
        counts = {}
        ma = 0
        leaves = 0
        def verify(al,a,x,xu,depth=0):
            nonlocal ma, leaves
            if x > xu:
                return
            reason = prove(j,al,a,x,xu)
            if reason is None:
                leaves += 1
                ma = max(ma,depth)
                return
            counts[reason]=counts.get(reason,0)+1
            assert depth < 25, (reason,j,*map(float,(al,a,x,xu)))
            if al < a:
                mid=(al+a)/2
                for l,r in ((al,mid),(mid,a)):
                    verify(l,r,l/(1+l),min(end,r),depth+1)
            else:
                mid=(x+xu)/2
                for l,r in ((x,mid),(mid,xu)):
                    verify(al,a,l,r,depth+1)
        for n in range(nmin,31):
            a = Q(1,n)
            verify(a,a,Q(1,n+1),min(end,a))
        verify(Q(0),Q(1,31),Q(0),Q(1,31))
        assert (leaves, ma) == ((48, 39, 37)[j], 4)
        print("format, final boxes, depth, refinements", j, leaves, ma, counts)


def curve(j, x, rho, from_right):
    """Independently enclose the objective and certify the derivative sign at c=1."""
    from verify_few import ex, risk
    if x:
        n = x.denominator//x.numerator - int(from_right and x.numerator == 1)
        a, e = Q(1, n), Q(1, n+1)
        assert e <= x <= a
        y = ((x-e)*a*a+(a-x)*e*e)/(a-e)
    else:
        a = e = y = Q(0)
    r = (1+x)/2
    q, p = (1+y)/(1+x), (x-y)/(1-x)
    info = r*q*q+j*(1-r)*p*p
    d = a+e
    L = q*q/2-d*q-j*((1-d)*p+p*p/2)
    # Derivative proportional to (1-rho)*L*exp((r*r-info)/2)-rho*sqrt(info).
    y = r*r-info
    assert -1 <= y < 0
    if from_right:
        assert L <= 0 or rho*rho*info > ((1-rho)*L)**2*ex(y, 24)
    else:
        assert L > 0 and rho*rho*info < ((1-rho)*L)**2*ex(y, 25)
    return [(1-rho)*u+rho*v for u, v in zip(risk(info), risk(r*r))]


def phase():
    from refresh import bracket, limiting_error
    from verify_few import ex, phi, root
    # rho* = exp(-1/8)/(sqrt(2)+exp(-1/8)).
    a, b = ex(Q(-1, 8), 17), ex(Q(-1, 8), 16)
    l, h = root(Q(2))
    lo, hi = a/(h+a), b/(l+b)
    assert Q(".3842438635820") < lo < hi < Q(".3842438635821")
    g, G = phi(Q(1, 4))
    coeff = g/(2*hi*(1-lo)**2), G/(2*lo*(1-hi)**2)
    for j, v in enumerate((".034522384", ".019179102")):
        delta = Q(1, 10+4*j)-Q(1, 14+4*j)
        assert max(abs(t*delta-Q(v)) for t in coeff) < Q(1, 2*10**9)
    print("Critical rate and adjacent quadratic coefficients", float(lo),
          *(float(coeff[0]*(Q(1, t)-Q(1, t+4))) for t in (10, 14)))
    for rate, shown in [
            ("0", [".251009267", ".247832558", ".246016031"]),
            (".1", [".253455966", ".251514222", ".250409630"]),
            (".2", [".256718774", ".255794737", ".255281109"]),
            (".3", [".261146786", ".260928349", ".260807152"]),
            (".38", [".265891465", ".265890847", ".265890503"]),
            (".39", [".266577177"]*3),
            (".4", [".267265052"]*3),
            ("1", [".308537539"]*3)]:
        rho = Q(rate)
        for j in range(3):
            x, y = bracket(10**7, j, rho)
            # A positive endpoint x=.2 can be the plain maximum at a corner.
            if x:
                curve(j, x, rho, False)
            if y != Q(".2"):
                curve(j, y, rho, True)
            assert y-x <= Q(1, 10**14)
            # A chord has |J'|<=2 and sqrt(J)>.5. Use a Lipschitz allowance.
            value = curve(j, x, rho, x == 0)
            exact = Q(shown[j])
            assert max(abs(t-exact) for t in value)+2*(y-x) < Q(1, 2*10**9)
            assert abs(float(value[0])-limiting_error(j, rho)) < 1e-13
            # Check the displayed six-place percentage directly. At rho=.38
            # the nine-place risk rounds onto a percentage rounding boundary.
            rounded = round(10**8*value[0])
            assert max(abs(t*10**8-rounded) for t in value)+2*10**8*(y-x) < Q(1, 2)
            if rate == ".38" and j == 0:
                assert rounded == 26589146
            if j:
                printed = {"0": (174377, 131712), ".1": (138462, 104406),
                           ".2": (98361, 72616), ".3": (47423, 36505),
                           ".38": (2552, 1984)}.get(rate, (0, 0))[j-1]
                for endpoint in (x, y):
                    # Bound the disputed weight at both ends of this bracket.
                    if endpoint:
                        n = endpoint.denominator//endpoint.numerator
                        nu = ((2*n+1)*endpoint-1)/(n*(n+1))
                        w = (endpoint-nu)*(1+endpoint)/((1-endpoint)*(1+nu))
                    else:
                        w = Q(0)
                    assert abs(w*10**6-printed) < Q(1, 2)
        print(rate, *shown)
    # Verify the predicted rate of approach without subtracting rounded values.
    for rho in (Q(".384"), Q(".3842"), Q(".38424")):
        values = []
        for j in range(3):
            x, y = bracket(10**11, j, rho)
            a, b = curve(j, x, rho, False)
            curve(j, y, rho, True)
            values.append((a, b+2*(y-x)))
        for j in (0, 1):
            v, w = values[j], values[j+1]
            delta = Q(1, 10+4*j)-Q(1, 14+4*j)
            assert (v[0]-w[1])/(hi-rho)**2 > Q(".99")*coeff[1]*delta
            assert (v[1]-w[0])/(lo-rho)**2 < Q("1.01")*coeff[0]*delta


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    run()
    phase()
