"""Rational scalar and matching certificates for the two-draw unanimity proof."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations_with_replacement, permutations, product
from math import comb, factorial


def bernstein(f, lo, hi, n):
    """Exact Bernstein coefficients on the given interval, degree at most n."""
    lo, hi = Q(lo), Q(hi)
    rows = []
    for j in range(n+1):
        u = Q(j, n)
        rows.append([comb(n, k)*u**k*(1-u)**(n-k) for k in range(n+1)]
                    + [f(lo+(hi-lo)*u)])
    for k in range(n+1):
        pivot = rows[k][k]
        assert pivot
        rows[k] = [a/pivot for a in rows[k]]
        for j in range(n+1):
            if k != j:
                factor = rows[j][k]
                rows[j] = [a-factor*b for a, b in zip(rows[j], rows[k])]
    v = [r[-1] for r in rows]
    for i in range(n+2):
        u = Q(i, n+1)
        assert sum(a*comb(n, k)*u**k*(1-u)**(n-k)
                   for k, a in enumerate(v)) == f(lo+(hi-lo)*u)
    assert min(v) > 0
    return min(v)


def certificates():
    k, l, h, K = map(Q, [".15", ".17", ".26", ".246"])
    x = (1-Q("1.04")**2/Q("2.4"))/2
    assert sum((-x)**j/factorial(j) for j in range(5))**2 < 4*Q("2.4")*K**2
    assert Q(".912")**2 < 1/Q("1.2") < 2/Q("1.2") < Q("1.291")**2
    assert Q("1.2")*Q(".981")**2-1-Q(".04") < Q(".16")
    assert Q(".08") > Q(".45")*Q(".16")
    assert Q(".45")*Q(".019") > Q(".10")*Q(".04")+Q(".45")*Q(".04")**2
    for m, n, bound in [(1, 1, Q(".45")), (2, 3, Q("1.32"))]:
        a = m*k-m*l/5-n*h/25
        b = m*l+2*n*h/5
        assert a > 0 and n*h+b*b/(4*a) < bound

    def coeff(t):
        r = Q("1.2")*(t+1)
        a = Q(".52")*(t+2)*t-k*r*r*t*t-K*Q("1.04")**2
        b = -t+l*r*t*t+2*K*Q("1.04")
        c = h*t*t-K
        return (a-Q(".45")*t*t, b+Q(".10")*t*t, -b-Q(".08")*t*t,
                c+Q(".45")*(1-t)*t*t, a, 4*a*c-b*b)

    bounds = []
    for j, n in enumerate([4, 3, 3, 3, 4, 6]):
        lo, hi = (".912", ".981") if j < 4 else (".981", "1.291")
        bounds.append(bernstein(lambda t: coeff(t)[j], lo, hi, n))

    def g(t):
        pos = -k+(l+h)*t+2*h*t*t
        neg = -k+l*t+3*h*t*t
        return (Q(0), pos, pos+neg)

    def row(p, b, high):
        x = p-Q(".2")
        R = x*(p-Q(7, 30))-Q("1.32")*p*p*x*x-p*(1-p)**2*b
        return p*R+high*Q(".64")*p**4*x*x-Q(".00025")

    assert g(Q(".26"))[1] < 0
    assert 1-Q("1.32")*Q(".26")**2 > Q(".9")
    assert Q(".74")/3240 < Q(".00025")
    assert Q(".87")*Q(".9")**2 > Q(".64")
    for lo, hi in [(".26", ".4"), (".4", ".8"), (".8", "1")]:
        for i in range(3):
            def poly(p):
                return row(p, g(p)[i], int(lo == ".8"))
            bounds.append(bernstein(poly, lo, hi, 6))
    print("Bernstein minima in units of 1e-6, rounded down:")
    print([int(v*10**6) for v in bounds])
    assert min(bounds) > Q(1, 10**6)


def law(d, masks):
    """Exhaust all two draws and the independent truth for this discrete law."""
    N=len(masks)
    universe=set()
    for m in masks: universe.update(i for i in range(d*d) if m>>i&1)
    rows={m:tuple(i for i in universe if m>>i&1) for m in masks}
    freq=Counter(i for m in masks for i in rows[m])
    joint=Counter((i,j) for m in masks for i in rows[m] for j in rows[m])
    A=[sum(freq[i] for i in rows[m]) for m in masks]
    B=[sum(freq[i]**2 for i in rows[m]) for m in masks]
    sa,sb=sum(A),sum(B)
    cv=2*(N*sum(a*a for a in A)-sa*sa)
    cvu=2*(N*sum(a*b for a,b in zip(A,B))-sa*sb)
    cu=3*(N*sum(b*b for b in B)-sb*sb)
    for i,a in freq.items():
        plus,minus=[0]*d,[0]*d
        for j,b in freq.items():
            c=N*joint[i,j]-a*b
            (plus if c>0 else minus)[j//d]+=abs(c)
            cv+=c*c
            cvu+=a*c*c
            cu+=(3*a*b+c)*c*c
        assert max(plus+minus)<=a*(N-a)
    sx=sy=xx=xy=yy=total=0
    for m,n in product(masks,repeat=2):
        v=(m&n).bit_count()
        sx+=v
        xx+=v*v
        for r in masks:
            u=(m&n&r).bit_count()
            sy+=u
            xy+=u*v
            yy+=u*u
            s,t=5*v-d,25*u-d
            # Right hand side of (P) multiplied by 187500*d**2.
            total+=16250*s*d-7500*t*d-1125*s*s+255*s*t+78*t*t
    assert (sx,sy)==(sa,sb)
    assert (xx*N*N-sa*sa,xy*N*N-sa*sb,yy*N**3-sb**2)==(cv,cvu,cu)
    assert total<=0,(d,masks,total)
    return total


def matching(d,seq):
    return sum(1<<(d*i+j) for i,j in enumerate(seq) if j!=-1)


def stress():
    for d,N,full in ((2,7,False),(3,3,False),(4,3,True)):
        states=[matching(d,s) for s in (permutations(range(d)) if full else product(range(-1,d),repeat=d))
                if len(set(s)-{-1})==d-s.count(-1)]
        count=0
        for masks in combinations_with_replacement(states,N):
            law(d,masks)
            count+=1
        assert count==comb(len(states)+N-1,N)
        print("Exhaustive laws:",d,N,full,count)
    shifts=[matching(5,[(i+j)%5 for i in range(5)]) for j in range(5)]
    for masks in [shifts,[shifts[0]]*9+[0],[shifts[0]]*9+[shifts[1]],shifts+[0],
                  [shifts[0]]*4+shifts[1:],[shifts[0]]*8+[shifts[1]]+[0]]:
        law(5,masks)
    print("Six additional completely dependent or deficient laws passed.")

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    certificates()
    stress()
