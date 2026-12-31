"""Independent exact checks for the cycle-subset posterior proof. No input files."""
from collections import Counter, defaultdict
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, exp, factorial, fsum, prod, sqrt
import numpy as np


def types(n, top):
    if n == 0:
        yield ()
    for k in range(min(n, top), 0, -1):
        for suffix in types(n - k, k):
            yield (k,) + suffix


def multiplicity(t):
    return factorial(sum(t)) // prod(l**v * factorial(v) for l, v in Counter(t).items())


@lru_cache(maxsize=None)
def d(alpha, k):
    if k == 0:
        return Fr(1)
    return d(alpha, k - 1) * (alpha + k - 1) / k


@lru_cache(maxsize=None)
def subset_counts(t):
    c = [1] + [0] * sum(t)
    for v in t:
        for x in reversed(range(v, len(c))):
            c[x] += c[x - v]
    assert sum(c) == 1 << len(t)
    assert c == c[::-1]
    return tuple(c)


def shifted_energy(t):
    n = sum(t)
    a = subset_counts(t)
    h = [sqrt((n + 1)/(i+1)) for i in range(2*n+1)]
    end = sum(w * h[k] for k, w in enumerate(a)) / sum(a)
    dist = [0] * (2*n+1)
    for i, x in enumerate(a):
        for j, y in enumerate(a):
            dist[i-j+n] += x*y
    energies = [sum(w*h[abs(k-n+u)] for k,w in enumerate(dist)) / 4**len(t)
                for u in range(n+1)]
    assert all(x <= energies[0]+1e-12 for x in energies)
    return end, energies[0]


def check_cuts(n):
    # Average the exact conditional laws over all uniform-permutation types.
    half, quarter = Fr(1, 2), Fr(1, 4)
    fac = factorial(n)
    denom = fac * 4**n
    grid = [[0]*(n+1) for _ in range(n+1)]
    moment = 0.
    count = 0
    for t in types(n, n):
        weight = multiplicity(t)
        count += weight
        cuts = subset_counts(t)
        coef = weight * 4**(n-len(t))
        for a, w in enumerate(cuts):
            for b, v in enumerate(cuts):
                grid[a][b] += coef*w*v
        A, B = shifted_energy(t)
        moment += weight / fac * sqrt(A+B)
    assert count == fac
    for a,row in enumerate(grid):
        assert Fr(sum(row), denom) == d(half, a) * d(half, n-a)
        for b,w in enumerate(row):
            expected = sum(d(quarter, k)*d(quarter, a-k)*d(quarter, b-k)*
                           d(quarter, n-a-b+k)
                           for k in range(max(0,a+b-n),min(a,b)+1))
            assert Fr(w,denom) == expected
    if n:
        # Unequal marks on a distinguished cycle, positive orientation.
        exact = Counter()
        for l in range(1,n+1):
            for t in types(n-l, n-l):
                coef = Fr(multiplicity(t), n*factorial(n-l)*4**len(t))
                a = subset_counts(t)
                for k,w in enumerate(a):
                    for j,v in enumerate(a):
                        exact[l+k-j] += coef*w*v
        formula = Counter()
        for w in range(n):
            for v in range(n-w):
                formula[n-2*v-w] += d(quarter+1,n-1-v-w)*d(quarter,v)*d(half,w)/n
        assert exact == formula and sum(exact.values()) == 1
    return moment


def allocations(lengths, b, g):
    """All labeled bins containing distinguished cycles of the given lengths."""
    slots = [None]*len(lengths)
    def visit(k, space):
        if k == len(lengths):
            assert not any(space)
            yield tuple(slots)
            return
        for h in range(g):
            if space[h] < lengths[k]:
                continue
            space[h] -= lengths[k]
            slots[k] = h
            yield from visit(k+1,space)
            space[h] += lengths[k]
    yield from visit(0,[b]*g)


def prob_nums(src,don,s):
    a, y = subset_counts(src), subset_counts(don)
    return sum(u*y[k+s] for k,u in enumerate(a)), sum(u*y[k] for k,u in enumerate(a))


def flow_test(lens, i, j, b, g, allocs):
    """Check every input and output multiplicity for each two-group union."""
    s = lens[j]
    by_union = defaultdict(lambda: [0,0])
    # A fixed g,h, all other labels frozen, and i in g determine a block.
    def block(r,a,h):
        return a,h,tuple(-1 if u in (a,h) else u for u in r)
    nhit = 0
    for r in allocs:
        a = r[i]
        if a == r[j]:
            nhit += 1
            for h in range(g):
                if h != a:
                    by_union[block(r,a,h)][0] += 1
        else:
            by_union[block(r,a,r[j])][1] += 1
    count = 0
    reciprocal = Fr(0)
    sent = Fr(0)
    for r in allocs:
        a = r[i]
        if a != r[j]:
            continue
        src = tuple(x for k, x in enumerate(lens) if k not in (i, j) and r[k] == a)
        delta = Fr(0)
        for h in range(g):
            if h == a:
                continue
            donor = tuple(x for k, x in enumerate(lens) if r[k] == h)
            separated, together = prob_nums(src, donor, s)
            assert by_union[block(r, a, h)] == [together, separated]
            delta += Fr(separated, separated+together)
            count += 1
        sent += delta
        reciprocal += 1/(1+delta)
    # Sum incoming weights independently in each block of allocations.
    incoming = sum(Fr(t*u, t+u) for t, u in by_union.values())
    assert incoming == sent <= len(allocs)-nhit
    p = Fr(nhit, len(allocs))
    assert p**2 <= reciprocal/len(allocs)
    return p, count


def check_post(b,g):
    m = b*g
    prob = total = within = 0
    npost = nflow = 0
    for lens in types(m,b):
        allocs = list(allocations(lens,b,g))
        if not allocs:
            continue
        npost += 1
        # Marginal mass of observed cycle type from uniform labels and compatible permutations.
        p = Fr(multiplicity(lens)*len(allocs),factorial(m))
        prob += p
        within += p*sum(t*t for t in lens)/(b*b*g)
        count = Counter(lens)
        q = {}
        for i,j in permutations(range(len(lens)),2):
            key = lens[i],lens[j]
            if key not in q:
                q[key],nf = flow_test(lens,i,j,b,g,allocs)
                nflow += nf
            assert q[key] <= Fr(2*b,lens[j]*count[lens[j]])
        for j in range(len(lens)):
            assert sum(lens[i]*q[lens[i],lens[j]] for i in range(len(lens)) if i != j) == b-lens[j]
        extra = sum(lens[i]*lens[j]*q[lens[i],lens[j]]**2
                    for i,j in permutations(range(len(lens)),2))/(b*b)
        assert extra <= 2*b
        total += p*extra/g
    assert prob == 1
    assert within == Fr(b+1,2*b) and 0 <= total <= 1-within
    return npost,nflow,total


def finite_sign_counterexample():
    """Compute the odd part of the exact likelihood by enumerating true matches."""
    x = (-1,-1,1,1,1,1)
    y = (1,1,-1,-1,1,1)
    b,g = 3,2
    assert Fr(sum(a*d for a,d in zip(x,y)),b) == Fr(-2,3)
    coeffs = [0]*7
    count = 0
    for assignment in allocations((1,)*6,b,g):
        a = tuple(i for i in range(6) if assignment[i] == 0)
        d = tuple(i for i in range(6) if assignment[i] == 1)
        for left in permutations(a):
            for right in permutations(d):
                poly = [1]+[0]*6
                for i,j in zip(a+d,left+right):
                    for k in range(6,0,-1):
                        poly[k] += x[i]*y[j]*poly[k-1]
                coeffs = [r+s for r,s in zip(coeffs,poly)]
                count += 1
    assert count == 20*6*6
    odd = [Fr(v,count) for v in coeffs[1::2]]
    assert odd == [Fr(2,15), Fr(52,45), Fr(2,15)]
    return odd


def profile_matrix(sizes):
    index = np.repeat(np.arange(len(sizes)), sizes)
    return (index[:, None] == index[None, :]).astype(float)


def perm_maps(blocks, free):
    """Ground truth law of shuffle on a display sorted by marks."""
    n = sum(blocks)
    starts = np.cumsum((0,) + blocks)
    moved = [permutations(range(a, b)) for a, b in zip(starts[:-1], starts[1:])]
    all_free = list(permutations(range(n, n + free)))
    for pair in product(*moved):
        common = sum(pair, ())
        for u, v in product(all_free, repeat=2):
            yield common + u, common + v


def check_routings():
    """All partial injections and binary mark assignments on four positions."""
    m, b, K = 4, 2, 2
    profiles = [(2, 2), (2, 1, 1), (1, 1, 1, 1)]
    n_routes = n_shuffles = 0
    coordinate = tuple(range(m))
    for n in range(m + 1):
        for colors in product(range(K), repeat=n):
            order = sorted(range(n), key=colors.__getitem__)
            sizes = tuple(colors.count(k) for k in range(K) if k in colors)
            blocks = sizes + ((m - n,) if m > n else ())
            uv = np.array(list(perm_maps(sizes, m - n)), dtype=int)
            assert len(uv) == factorial(m - n) ** 2 * int(np.prod([factorial(t) for t in sizes]))
            P = profile_matrix(blocks)
            P = P / P.sum(axis=1)[:, None]
            assert np.allclose(P @ P, P)
            for left, right in product(combinations(coordinate, n), permutations(coordinate, n)):
                row = [left[i] for i in order] + [i for i in coordinate if i not in left]
                col = [right[i] for i in order] + [i for i in coordinate if i not in right]
                for profile in profiles:
                    W = profile_matrix(profile)[np.ix_(row, col)] / b
                    replicas = W[uv[:, 0, :, None], uv[:, 1, None, :]]
                    B = replicas.mean(axis=0)
                    flat = P @ W @ P
                    residual = np.zeros_like(flat)
                    start = 0
                    for s in sizes:
                        cell = slice(start, start + s)
                        if s > 1:
                            A = W[cell, cell]
                            d = np.trace(A) / s
                            o = (A.sum() - np.trace(A)) / (s * (s - 1))
                            residual[cell, cell] = (d - o) * (np.eye(s) - 1 / s)
                        start += s
                    assert np.max(np.abs(flat + residual - B)) < 1e-12
                    assert abs((flat * residual).sum()) < 1e-12
                    assert (residual ** 2).sum() <= sum(s - 1 for s in sizes) / b ** 2 + 1e-12
                    assert (flat ** 2).sum() <= sum((s / b) ** 2 for s in profile[:len(blocks)]) + 1e-12
                    energy = (B ** 2).sum()
                    assert np.max(np.abs((replicas * B).sum(axis=(1, 2)) - energy)) < 1e-12
                    assert abs((replicas * W).sum(axis=(1, 2)).mean() - energy) < 1e-12
                    n_routes += 1
                    n_shuffles += len(uv)
    print(f"Mark geometry: {n_routes} routes x profiles, {n_shuffles} shuffle maps")


def exact_group_error(b, G, c):
    """L² error via finite binomial sums for known groups, one aligned true pair per row."""
    eta = c / sqrt(G)
    def mgf(t, correlation):
        terms = []
        for k in range(b + 1):
            u = t * (2 * k - b) / b
            r = exp(u)
            positive = ((1 + correlation) * r + (1 - correlation) / r) / 2
            negative = ((1 - correlation) * r + (1 + correlation) / r) / 2
            terms.append((comb(b, k) / 2 ** b) * positive ** k * negative ** (b - k))
        return fsum(terms)
    ll = fsum(eta ** (2 * j) for j in range(b + 1)) ** G
    tt = exp(-c ** 2) * mgf(2 * eta, 0) ** G
    lt = exp(-c ** 2 / 2) * mgf(eta, eta) ** G
    return ll + tt - 2 * lt


def check_known_groups():
    errors = [exact_group_error(b, b ** 2, 1.) for b in (4, 8, 16, 32, 64, 128)]
    assert all(a > b > 0 for a, b in zip(errors[:-1], errors[1:]))
    print("Known-group squared L² error (b=4,8,...,128, G=b², c=1):", [float(f"{x:.6g}") for x in errors])


def check_transitivity():
    possibilities = 0
    for b in range(1, 6):
        failures = 0
        for a, d in product(permutations(range(b)), repeat=2):
            orbit = {0}
            while True:
                enlarged = orbit | {a[i] for i in orbit} | {d[i] for i in orbit}
                if enlarged == orbit:
                    break
                orbit = enlarged
            possibilities += 1
            failures += len(orbit) < b
        upper = sum(1 / comb(b, s) for s in range(1, b // 2 + 1))
        assert failures / factorial(b) ** 2 <= upper + 1e-12
    print(f"Transitivity: {possibilities} ordered pairs of within-group permutations")


def edge_budget():
    # Enumerate t-proposal histories before doing the statistical test.
    cases = 0
    for b in (2, 3, 4):
        for t in (1, 2, 3):
            mass = union = total = square = 0
            for perms in product(permutations(range(b)), repeat=t):
                mult = Counter((i, j) for p in perms for i, j in enumerate(p))
                norm = sum(w*w for w in mult.values())
                total += norm
                square += norm**2
                mass += 1
                union += len(mult)
                assert (b*t)**2 <= len(mult)*norm
            assert Fr(total, mass) == t*(b+t-1)
            assert Fr(square, mass)-Fr(total, mass)**2 == 2*t*(t-1)
            assert Fr(union, mass) == b*b*(1-Fr(b-1, b)**t)
            cases += mass
    print("Averaging and distinct-edge identities:", cases, "histories")


if __name__ == "__main__":
    for n in range(19):
        check_cuts(n)
    print("Cycle subset laws through n=18 passed")
    profiles = moves = 0
    for g, end in [(2, 7), (3, 4)]:
        for b in range(2, end+1):
            n, count, _ = check_post(b, g)
            profiles += n
            moves += count
    print("Posterior overlap:", profiles, "profiles and", moves, "exchange counts")
    print("Finite counterexample:", finite_sign_counterexample())
    check_routings()
    check_known_groups()
    check_transitivity()
    edge_budget()
