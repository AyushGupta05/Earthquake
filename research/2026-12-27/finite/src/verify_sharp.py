"""Exact inequalities and posterior checks for the two-draw saddle points."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb

from sharp import _curve
from verify_few import ex, fourier, norm0, norm1, phi, pi0, pi1, risk, root
from verify_unanimity import bernstein


def parameters(j, fifth):
    # Intervals enclose the two stationary points, never estimated from data.
    if fifth:
        x, b, y = Q(1, 7), Q(1, 5), Q(1, 49)
        d, n, info = Q(103, 84), Q(256, 245), Q(16384, 35329)
        v, w = x, Q(403, 2884)
        assert d == (1+b*b)/(1-b*b)+x and n == 1+b*x+(1-b)*y
        assert n/(2*d) == b+(1-b)*(v+w)
        assert n*n/(2*(1-b*b)*d) == info
        assert Q(".24793714155") < risk(info)[0] < risk(info)[1] < Q(".24793714156")
        return (v, w, x, x, b, b, d, d, n, n, info, info)

    v, w = Q(1, 4+2*j), Q(1, 5+2*j)
    if j == 1:
        xl, xh = Q(".1548087773850"), Q(".1548087773851")
        low, high = Q(".24783255799"), Q(".24783255800")
    else:
        xl, xh = Q(".1193986460914"), Q(".1193986460915")
        low, high = Q(".24601603072"), Q(".24601603073")
    assert w < xl < xh < v and _curve(j, xl)[1] < 0 < _curve(j, xh)[1]
    yl, yh = ((v+w)*x-v*w for x in (xl, xh))
    # q decreases and u increases.
    ql, qh = (1+yh)/(1+xh), (1+yl)/(1+xl)
    ul, uh = (xl-yl)/(1-xl), (xh-yh)/(1-xh)
    bl, bh = j*ul/qh, j*uh/ql
    assert _curve(j, xl)[2] == bl and _curve(j, xh)[2] == bh
    dl = (1+bl*bl/j)/(1-bl*bl/j)+xl
    dh = (1+bh*bh/j)/(1-bh*bh/j)+xh
    nl, nh = 1+bl*xl+(1-bh)*yl, 1+bh*xh+(1-bl)*yh
    il = ((1+xl)*ql**2+j*(1-xh)*ul**2)/2
    ih = ((1+xh)*qh**2+j*(1-xl)*uh**2)/2
    assert low < risk(ih)[0] < risk(il)[1] < high
    assert Q(".46") < il < ih < Q(".48")
    if j == 1:
        assert Q(".4642053750") < il < ih < Q(".4642053751")
        assert Q(".17437710494") < bl < bh < Q(".17437710496")
    else:
        assert Q(".4720794830") < il < ih < Q(".4720794831")
        assert Q(".26342373905") < bl < bh < Q(".26342373906")
    return (v, w, xl, xh, bl, bh, dl, dh, nl, nh, il, ih)


def scalar(j, fifth=False):
    v, w, xl, xh, bl, bh, dl, dh, nl, nh, il, ih = parameters(j, fifth)
    gl, gh = 1-bh, 1-bl
    d = v+w
    k = l = Q(".145")
    if j == 1:
        h, cap, a, z = map(Q, [".272", ".25", ".934", "1.304"])
        cm, cv, credit = map(Q, ["1", "2.5", "1.47"])
    else:
        h, cap, a, z = map(Q, [".28", ".254", ".948", "1.32"])
        cm, cv, credit = map(Q, [".90", "1.8", ".88"])
    assert ex((ih-1)/2, 4)**2 < 8*(1-bh*bh/j)*dl*cap**2
    assert a*a < 1-xh/dl < 1+(1-xl)/dl < z*z
    assert bh+gh*xh-(nl-1) < Q(".32") and nh-1 < Q(".047")
    assert Q(".10") > Q(".21")*Q(".32")
    assert Q(".43")*Q(".02") > Q(".13")*Q(".047")+Q(".21")*Q(".047")**2

    def av(x):
        return nl*(x+2)*x/2-k*dh**2*(x+1)**2*x*x-cap*nh**2

    def bottom(x):
        return -x+l*dl*(x+1)*x*x+2*cap*nl

    def top(x):
        return -x+l*dh*(x+1)*x*x+2*cap*nh

    def c(x):
        return h*x*x-cap

    bounds = []
    for f, degree in [(lambda x: av(x)-Q(".43"), 4),
                      (lambda x: bottom(x)+Q(".13"), 3),
                      (lambda x: -top(x)-Q(".10"), 3),
                      (lambda x: c(x)+Q(".21")*(1-x), 2)]:
        bounds.append(bernstein(f, a, ".98", degree))
    for f, degree in [(av, 4), (lambda x: 4*av(x)*c(x)-bottom(x)**2, 6),
                      (lambda x: 4*av(x)*c(x)-top(x)**2, 6)]:
        bounds.append(bernstein(f, ".98", z, degree))

    slope = d+(1-d)*bh
    f = k-l*slope-h*slope**2
    u = 2*k-l*(bh+2*gh*d)-h*(2*bh*bh+4*bh*gh*d+3*gh*gh*d*d)
    assert f > 0 and gh**2*(h+(l+2*h*slope)**2/(4*f)) < cm
    assert u > 0 and gh**2*(3*h+(2*l+4*bh*h+6*h*gh*d)**2/(4*u)) < cv

    def penalty(p):
        t = -k+l*gh*p+h*(bh**2+2*bh*gh*p)
        pos = t+h*gh**2*(2*p*p+p)
        neg = t+3*h*gh**2*p*p
        return 0, pos, pos+neg

    assert v > w and v-w <= Q(1, 42)
    assert v*w <= Q(1, 42) and (Q(".26")-v)*(Q(".26")-w) < Q(1, 42)
    assert int(1/v)*v == 1 and (int(1/v)+1)*w >= 1
    assert penalty(Q(".26"))[1] < 0
    assert (gl-cv/42)*(v-Q(".06"))*(w-Q(".06")) > gh*v*(v-w)
    assert gl*(Q(".06")-Q(1, 42)) > cv*Q(".26")*Q(".15")**2
    assert max(v-Q(".06"), Q(".26")-w) < Q(".15")
    assert (gh+cv/7056)/7056 < Q(".00012")
    assert Q(".01")*Q(".6")*(Q(".6")-v)*(Q(".6")-w) > Q(1, 7056)
    assert (cv-cm)*Q(".99")**2 > credit
    for lo, hi in [(".26", ".4"), (".4", ".6"), (".6", "1")]:
        for i in range(3):
            def polynomial(p):
                delta = (p-v)*(p-w)
                r = gl*delta-cv*delta**2-p*(1-p)**2*penalty(p)[i]
                return p*r+int(lo == ".6")*credit*p*p*delta**2-Q(".00025")
            bounds.append(bernstein(polynomial, lo, hi, 6))
    print("Rule", "one fifth" if fifth else j, "risk in", float(risk(ih)[0]),
          float(risk(il)[1]), "min coefficients times 1e6", [int(b*10**6) for b in bounds])
    assert min(bounds) > Q(1 if j == 1 else 3, 1000)


def groups():
    total = 0
    for r in (6, 7, 8, 9):
        # Sum over every possible ordered triple of sampled shifts and
        # truth, counting the supports that contain all three.
        counts = Counter()
        for a, b, c in product(range(16), repeat=3):
            unique = len({a, b, c})
            counts[a ^ b, a ^ c] += comb(16-unique, r-unique)
        n = comb(16, r)*r**3
        assert sum(counts.values()) == n
        for j in range(16):
            mass = sum(counts[j, h] for h in range(16))
            assert Q(mass, n) == (Q(1, r) if not j else Q(r-1, 15*r))
            for h in range(16):
                prob = Q(1, r) if h in (0, j) else Q(r-2, 14*r) if j else Q(r-1, 15*r)
                assert Q(counts[j, h], mass) == prob <= Q(1, r)
                if j:
                    for i in range(16):
                        pair = {i, i ^ j}
                        other = {v ^ h for v in pair}
                        assert (other == pair) == (h in (0, j))
                        assert pair == other or pair.isdisjoint(other)
                total += 1
    print("Group conditional probabilities:", total)


def transpositions():
    # Verify the factor and the exact likelihood identity under both signs.
    eta = Q(1, 8)
    ratios = 0
    for i in range(9):
        for j in range(9-i):
            a, b = Q(i, 8), Q(j, 8)
            u, v = [2*eta*p/(1+eta**2*(a+b)) for p in (a+b, a-b)]
            for x, y, r, s in product((-1, 1), repeat=4):
                t0, t1 = x*r+y*s, x*s+y*r
                z = x*y*r*s
                def density(h):
                    val = (1-a-b+a*(1+h*eta*x*r)*(1+h*eta*y*s)
                           + b*(1+h*eta*x*s)*(1+h*eta*y*r))
                    assert val == 1+h*eta*(a*t0+b*t1)+eta*eta*z*(a+b)
                    return val
                assert density(1)/density(-1) == (((1+u)/(1-u))**((t0+t1)//4)
                                                  *((1+v)/(1-v))**((t0-t1)//4))
                ratios += 1
    print("Transposition likelihood ratios:", ratios)


def finite():
    # The rational normal and derivative comparisons at the smallest sizes.
    m = 10000
    assert phi(Q(1))[1] < Q(".242")
    v = Q(".49995")
    assert Q(".242")/v < Q(".485")
    assert phi(0)[1]/(2*v*root(v)[0]) < Q(".565")
    assert Q(".485")/2+Q(".565")*2*Q(".132")**2 < Q(".263")
    assert Q(".34")+Q(".15")*root(2)[1]+Q(".248")+Q(".012") < Q(".813")
    assert Q(".263")+Q(".813") < Q("1.1")
    for limit, upper in [(".24783255800", ".247943"), (".24793714156", ".248048"),
                         (".24601603073", ".246127")]:
        assert Q(limit)+Q("1.1")/m+Q(1, m*m) < Q(upper)
    assert Q(".248048")+Q(".403")*Q(".0048") < Q(".25")
    assert phi(0)[1]*(1/root(2)[0]+root(2)[1]) < 1
    m = 50000
    assert Q(".24601603073")+Q("1.1")/m+Q(1, m*m) < Q(".246039")
    assert Q(".24783255799")-Q(78, m) > Q(".24627255")
    r = Q(".9999")
    _, _, _, _, _, _, _, _, _, _, il, ih = parameters(1, False)
    steep = phi(il)[1]/(2*root(il)[0])
    assert steep < Q(".233")
    def tangent(z):
        return risk(il)[1]+steep*(ih-z)
    assert risk(Q(1, 4))[0]-tangent(Q(1, 4)) > Q(".010") > Q(134+53, m)
    assert (1-root(Q(".1")/r)[1])/2-tangent(Q(".1")) > Q(".009")
    assert Q(".009") > Q("1.6")/root(Q(m))[0]
    assert max(Q(n, 2)-16*(n//32) for n in range(32)) == Q(31, 2)
    assert Q(1, 6)**2-Q(1, 7)**2-Q(5, 6)**2/4 < 0
    assert Q(8, 6)*Q(5, 6) == Q(10, 9)
    assert Q(2*m, m-2) < Q("2.001")
    assert Q("2.001")+16*Q(12, 7)+2*Q(6, 7)**2*Q(10, 9) < 32

    # Residual density, independent mixture, localization.
    e = Q("2.719")
    assert ex(Q(1), 10)+Q(2, 39916800) < e and ex(Q("2.31"), 10) > 10
    assert 1/(1-Q(1, 2*m)-Q(1, 3*m*m)) < Q("1.0001")
    assert e*(15+Q("1.0001")*(5+Q(1, 3))) < 56
    assert root(7*e)[1]/2 < Q("2.2")
    assert root(Q(56))[1]/2+Q("2.2")*(1+root(Q(10, m))[1]) < 6
    assert root(Q(10))[1]/2 < Q("1.6")
    assert Q(81*100*27, 256) < 855
    assert Q("3.2")+Q("2.5")*Q("2.31")+Q(855, 800) < Q("10.1")
    assert 1/r**2 < Q("1.001")
    assert Q(".81")/(4*r) < Q(".203")
    assert Q(".4")/(2*r**2) < Q(".21")
    for k, w, bound, margin in [(8, 3, 27, 34), (20, 5, 134, 53)]:
        assert m//k >= 2500 and root(Q(k))[1]/r < w
        replace = Q("1.001")/r**2*(Q(w, 3)+Q("4.1")*w*w/24)
        approx = (Q(".45")+Q(".203")+replace)*k+Q(".21")
        local = Q(".81")*root(Q(k))[1]*(Q("3.2")+Q("10.1")/Q(".9"))
        assert approx < bound and local+Q(855, m)/Q(".45")**3 < margin
    assert 27+34+6+Q(42, 4) < 78
    print("Finite allowances at 10,000 and 50,000 verified.")


def centered():
    m = 10000
    t, v, d = Q(1,14), Q(".42"), Q(".132")
    assert t-Q(1,m)-d**2>Q(".053")
    assert Q(1,2)-t==Q(3,7)
    assert 4*t+8*d**4<Q(".29")
    assert (1+3*t)**2/Q("1.99")**2 + (1+15*t)/199 < Q(".384")
    assert (root(Q(".29"))[1]+root(Q(".384"))[1])**2<Q("1.35")
    # e < 3, e > 2.7. Effective-unit tail, low frequencies and away tail.
    assert v-Q(3,7)*(1-Q(2,199)) < -Q(".004")
    a, b = Q(".1"), Q(".2")
    assert (1-b**2/6)**2/2>Q(".49") and v*(a-a**3/6)**2/2>Q(".002")
    assert Q(1,6)<Q(".17") and Q(1,3)-2*b**2/45>Q(".33")
    assert Q(1,1)/Q("3.84")-Q(".33")/2 < Q(".17")
    assert 1/(3*Q(".96"))<Q(".35")
    L=Q(".49")*v
    low=Q(".17")*(1+3*t)/(2*pi0*L**2)+Q(".35")*(1+7*t)/(4*root(pi0*L**3)[0])+1/(12*pi0*L)
    assert low<Q("1.70")
    assert pi1/(6*Q(".49")*(pi0-b)**2)<Q(".124")
    assert m*(10/pi0+1/(Q(".0042")*pi0*m)+1)/Q("2.7")**20<Q(".001")
    assert Q("1.70")+Q(".124")/v+Q(".001")<Q("2.01")
    # Taylor, gain and normal risk.
    assert phi(Q(1))[1]/v<Q(".58")
    assert norm1/(2*root(v**3)[0])<Q(".74")
    assert norm1/root(v)[0]<Q(".62")
    for z2 in (Q(".4999")**2,1/v):
        assert root(z2)[0]*norm0*ex(-z2/2,15)>Q(".16")
    assert Q(".66")*(1+3*t)/199<Q(".08")*Q(".053")
    total=Q("2.01")+Q(".62")+Q(".66")*(1+Q(2,m))+Q(".37")*Q("1.35")+Q(1,m)
    assert total<Q("3.8")<4
    pars=parameters(2,False)
    assert pars[5]/2<d
    upper=risk(pars[-2])[1]+Q(4,50000)
    assert upper < Q(".246097")
    assert t-Q(1,m)-Q(".175")**2 > Q(".04")
    print("Centered score allowance", float(total), "upper risk at 50,000", float(upper))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    scalar(1)
    scalar(1, True)
    scalar(2)
    groups()
    transpositions()
    fourier()
    finite()
    centered()
