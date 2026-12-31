"""Exact certificates for the two-draw decision alphabet bounds.

Recover Bernstein coefficients by Gaussian elimination at equally spaced
nodes. Check both the rectangle bound and the one-variable row inequalities.
The graph enumeration checks small side budgets and explicit tight examples.
"""
from fractions import Fraction as Q
from math import comb

from symbols import CAP, SHRINK
from verify_sharp import parameters
from verify_unanimity import bernstein

v, w, xl, xh, bl, bh, dl, dh, nl, nh, il, ih = parameters(2, False)
gl, gh = 1-bh, 1-bl
K = Q('.254')


def coeff(vals):
    n = len(vals)-1
    rows = []
    for i, val in enumerate(vals):
        t = Q(i, n)
        rows.append([comb(n, j)*t**j*(1-t)**(n-j) for j in range(n+1)]+[val])
    for j in range(n+1):
        pivot = rows[j][j]
        assert pivot
        rows[j] = [z/pivot for z in rows[j]]
        for i in range(n+1):
            if i != j:
                rows[i] = [z-rows[i][j]*y for z, y in zip(rows[i], rows[j])]
    return [row[-1] for row in rows]


def split(col, upper):
    def value(i):
        return sum(comb(i, j)*col[j] for j in range(i+1))/2**i
    if upper:
        return split(col[::-1], False)[::-1]
    return [value(i) for i in range(len(col))]


def children(grid, depth=0):
    smallest = min(map(min, grid))
    if smallest > 0:
        return [(smallest, depth)]
    assert depth < 20
    out = []
    for half in (False, True):
        out.extend(children([split(col, half) for col in zip(*grid)], depth+1))
    return out


def compressed(a, r, k, l, h):
    Vmax = 1-2*a
    y0, y1 = Q('-.042'), Q('.32')
    assert 0 < Vmax < xl and 0 < r <= 1
    assert 1-nh > y0 and bh+gh*xh+1-nl < y1
    assert 1+r*(nl+y0-1) > 0

    def poly(V, y):
        den = 1-V+2*a
        lo = ((1+V)*den+(r*bl)**2*(1-V)**2)/((1-bl**2/2)*dh)
        hi = ((1+V)*den+(r*bh)**2*(1-V)**2)/((1-bh**2/2)*dl)
        sl = V-xh
        f = nh/(2*dl)*sl-y-k*sl**2+l*sl*y+h*y**2-l*(xh-xl)
        pos = (1+2*K*nl)*(1+r*(nl+y-1))
        neg = (nh+K*nh**2-f)*hi+K*(1+r*(nh+y-1))**2*den
        return pos**2*lo*den-neg**2

    cols = [coeff([poly(Vmax*i/8, y0+(y1-y0)*j/4) for i in range(9)]) for j in range(5)]
    grid = [coeff(row) for row in zip(*cols)]
    # Check at distinct rational nodes as a second interpolation test.
    for i in range(10):
        for j in range(6):
            t, u = Q(i, 9), Q(j, 5)
            actual = sum(grid[z][w]*comb(8, z)*t**z*(1-t)**(8-z)
                         *comb(4, w)*u**w*(1-u)**(4-w)
                         for z in range(9) for w in range(5))
            assert poly(t*Vmax, y0+(y1-y0)*u) == actual
    leaves = children(grid)
    assert len(leaves) == 22 and max(t for _, t in leaves) <= 11
    least = min(q for q, _ in leaves)
    print('  compressed minimum',float(least),'depth',max(t for _,t in leaves),'tiles',len(leaves))
    return least


def check(a, r, k, l, h, Cv, credit, n, target, rowtarget):
    a,r,k,l,h,Cv,credit,target,rowtarget=map(Q,(a,r,k,l,h,Cv,credit,target,rowtarget))
    print('ratio',float(a),'weight scale',float(r))
    # New uncompressed upper polynomial dominates the original by PSD.
    assert Q('.145') >= k and h >= Q('.28')
    assert 4*(Q('.145')-k)*(h-Q('.28')) >= (Q('.145')-l)**2
    d = v+w
    A = d+(1-d)*bh
    Cm, expense = Q('.37'), Q('.10')
    assert k-l*A-h*A*A > 0 and xl > d/2 and (v-w)/2 < Q('.007')
    assert (l+2*h*A)*gh < Q('.288')
    assert Q('.288')*Q('.007')+Q('.096') < expense
    assert Q('.288')**2 == 4*Q('.096')*Q('.216')
    assert h*gh**2+Q('.216') < Cm
    T = 2*k-l*(bh+2*gh*d)-h*(2*bh**2+4*bh*gh*d+3*gh**2*d**2)
    assert T > 0 and gh**2*(3*h+(2*l+4*bh*h+6*h*gh*d)**2/(4*T)) < Cv

    def candidates(p):
        base = -k+l*gh*p+h*(bh**2+2*bh*gh*p)
        pos = base+h*gh**2*(2*p*p+p)
        neg = base+3*h*gh**2*p*p
        return 0, pos, pos+neg

    assert candidates(Q('.2'))[1] < 0
    assert (Q('.2')-v)*(Q('.2')-w) < v*w == Q(1,72)
    assert (v-w)**2/4 == Q(1,20736)
    assert (gl-expense-Cv*v*w)*(v-Q('.06'))*(w-Q('.06')) > (gh-expense)*v*(v-w)
    assert max(v-Q('.06'),Q('.2')-w) < Q('.09')
    assert (gl-expense)*(Q('.06')-v+w) > Cv*Q('.2')*Q('.09')**2
    assert ((gh-expense)+Cv/20736)/20736 < Q('.000032')
    assert Q('.01')*Q('.4')*(Q('.4')-v)*(Q('.4')-w) > Q(1,20736)
    assert (Cv-Cm)*Q('.99')**2 > credit

    bounds = []
    for L, H in [('.2','.4'),('.4','.6'),('.6','1')]:
        L, H = Q(L), Q(H)
        for i in range(3):
            def polynomial(p):
                delta = (p-v)*(p-w)
                R = (gl-expense)*delta-Cv*delta**2-p*(1-p)**2*candidates(p)[i]
                return p*R+int(L >= Q('.4'))*credit*p**2*delta**2-Q('.00025')
            bounds.extend(bernstein(polynomial,L+(H-L)*j/n,L+(H-L)*(j+1)/n,6)
                          for j in range(n))
    print('  row minimum beyond .00025',float(min(bounds)))
    assert min(bounds) > rowtarget
    assert compressed(a,r,k,l,h) > target


def independent(y):
    nu = (17 * y - 1) / 72
    q, p = (1 + nu) / (1 + y), (y - nu) / (1 - y)
    j = (1 + y) * q**2 / 2 + (1 - y) * p**2
    slope = (2 * Q(17, 72) * q - q**2) / 2 + 2 * Q(55, 72) * p + p**2
    return j, slope


y = Q(".1193986460914")
j, slope = independent(y)
j0 = Q(".4720794830959")
assert j - abs(slope) / 72 > j0


def necessary(x, d, kappa, target):
    x, d, kappa, target = map(Q, (x, d, kappa, target))
    mass = (x - Q(1, 9)) * 72
    assert 0 < mass < 1 and 0 < d < mass / 8

    def branch(z):
        v, u = x + z, (17 * x - 1) / 72 + z / 8
        q, p = (1 + u) / (1 + v), (x - u) / (1 - v)
        assert q > 2*p > 0
        return (1 + v) * q**2 / 2 + (1 - v) * p**2, p, (1 - v) / 2

    j_minus, p_minus, beta_minus = branch(-d)
    j_plus, _, beta_plus = branch(d)
    bound = beta_minus - (j_minus + j_plus - 2 * j0) / (kappa * p_minus**2)
    assert beta_plus < target < bound < beta_minus
    print('kappa', kappa, 'x', float(x), 'd', float(d), 'bound', float(bound),
          'strictly above', target)


def check_small_budgets():
    maxima = []
    for r in range(4):
        scores = []
        for t in range(min(2*r, 5) + 1):
            for d in range(min(r, t) + 1):
                e, s = t-d, 2*r-t
                f = Q(1, 6) if s <= 1 else Q(1, 4) if s <= 3 else Q(3, 8)
                a = Q(d*d, 3) + Q(e*e, 6) + 2*s*f
                assert a <= Q(5*r+3, 4)
                scores.append(a)
        maxima.append(max(scores))
    assert maxima == [0, 1, 3, Q(9, 2)]
    maxima = [0]*4
    for r in range(3):
        for t in range(min(2*r, 3) + 1):
            for d in range(max(0, t-r), min(r, t) + 1):
                e, s = t-d, 2*r-t
                if (d, e) in [(2, 0), (0, 2)]:
                    continue
                for cap in range(1 + int(r == 2 and s >= 2)):
                    f = Q(1, 4) if cap and not t else Q(3, 8)
                    a = Q(d*d+e*e, 4) + cap + f*(s-2*cap)
                    assert a <= Q(5*r+3, 8)
                    if r == 2:
                        maxima[t] = max(maxima[t], a)
    assert maxima == [Q(3, 2), Q(13, 8), Q(3, 2), Q(13, 8)]
    print("Checked all small-side budget inequalities")


def cycle_check(length, runs):
    """Length is number of rows. Use runs according to the extremal construction."""
    assert length >= 11 and 2*runs*5 <= 2*length and runs >= 3
    rows, cols, sizes = {}, {}, {}
    def mark(row, col, label):
        assert row % 2 == 0 and col % 2 == 1
        assert row not in rows and col not in cols
        k = sizes.get(label, 0)
        rows[row] = (label, k)
        cols[col] = (label, k)
        sizes[label] = k+1
    for i in range(2*runs):
        for a, b in [(0, 1), (3, 4)]:
            u, v = 5*i+a, 5*i+b
            mark(u, v, i) if u % 2 == 0 else mark(v, u, i)
    free_r = [j for j in range(0, 2*length, 2) if j not in rows]
    free_c = [j for j in range(1, 2*length, 2) if j not in cols]
    for i, (row, col) in enumerate(zip(free_r, free_c)):
        mark(row, col, i+2*runs)
    counts, orbit_sizes = {}, {}
    for row in rows:
        for col in [(row+1) % (2*length), (row-1) % (2*length)]:
            a, i = rows[row]
            b, j = cols[col]
            orbit = (a, b, a == b and i == j)
            orbit_sizes[orbit] = sizes[a]*sizes[b] if a != b else sizes[a]*(1 if i == j else sizes[a]-1)
            counts[orbit] = counts.get(orbit, 0) + 1
    retained = sum(Q(n*n, orbit_sizes[key]) for key, n in counts.items())
    loss = 2*length-retained
    gap = length-len(sizes)
    assert gap == 2*runs
    assert Q(3, 4)*gap <= loss <= Q(3, 4)*gap+1
    if 5*runs == length:
        assert Q(3, 4)*gap == loss
    return loss/gap


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    assert CAP == Q(".4505") and SHRINK == Q(".9981")
    check(CAP, SHRINK, '.113', '.135', '.281', '4.11', '3.66', 4, '1e-7', '.00021')
    necessary('.11862', '.0032', '1/2', '.4413073705')
    necessary('.11826', '.0048', '3/4', '.44180039')
    check_small_budgets()
    for length in [15, 20, 25, 30, 31, 47, 101, 1009, 10007]:
        print("rows", length, "loss / excess", cycle_check(length, length//5))
