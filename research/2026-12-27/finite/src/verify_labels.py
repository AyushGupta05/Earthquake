"""Independent finite checks of the swap-design and overlap proofs.

Masses, likelihoods and squared norms use exact arithmetic. Only the
normal limits use floating point. Run with assertions enabled.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import erfc, prod, sqrt
from pathlib import Path


def posterior(m, ell):
    """Integer mean matrix in coordinates of the first draw, and scale."""
    k, n = m//2, m//2+ell
    scale = 2*n*(n-1)
    p = [[0]*m for _ in range(m)]
    for i in range(n):
        p[i][:n] = [ell]*n
        p[i][i] = (2*k+ell)*(n-1)
    for i in range(n, m, 2):
        p[i][i:i+2] = p[i+1][i:i+2] = [scale//2]*2
    assert all(sum(row) == scale for row in p)
    return p, scale


def scrambled(p, scale, alignment, labels):
    """Average over entry orbits, then square and sum.

    Index output slots by the original left rows. A permutation
    completes a partial alignment. Label zero marks the independently
    shuffled suffix, whose completion order has no effect.
    """
    masses, sizes = Counter(), Counter()
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            cell = (a, b, bool(a and a == b and i == j))
            masses[cell] += p[i][alignment[j]]
            sizes[cell] += 1
    return sum(Q(masses[c]**2, sizes[c]*scale**2) for c in sizes)


def partitions(prefix, m):
    # Restricted growth strings for paired classes, with optional zeros.
    if len(prefix) == m:
        yield prefix
        return
    for a in range(max(prefix, default=0)+2):
        yield from partitions(prefix+(a,), m)


def check_upper(m, ell, alignment, labels):
    p, scale = posterior(m, ell)
    value = scrambled(p, scale, alignment, labels)
    n, r = m//2+ell, max(1, max(labels))
    u = sum(Q(v*v, scale**2) for row in p[:n] for v in row)
    direct = u+Q(m-n, 2)
    assert value <= min(direct, u+Q(m-n, 4)+Q(r+1, 2))
    if r == 1:
        active = [i for i in range(m) if labels[i]]
        diag = sum(p[i][alignment[i]] for i in active)
        contribution = Q(diag**2, max(len(active), 1)*scale**2)
        assert contribution <= Q(9*m, 16)
        assert value-contribution <= 5
    return value


def geometry():
    cases = 0
    for ell in (0, 2):
        for labels in partitions((), 4):
            for alignment in permutations(range(4)):
                check_upper(4, ell, alignment, labels)
                cases += 1
    assert cases == 2*52*24
    # Both targets are in the size-three class, neither aligned to
    # the given left row. Check the exceptional configuration.
    for ell in (0, 2):
        n = 4+ell
        pi = list(range(8))
        pi[0], pi[n], pi[n+1] = n, n+1, 0
        for other in (0, 2):
            labels = [1 if i in (0, n, n+1) else other for i in range(8)]
            check_upper(8, ell, pi, labels)
    full = check_upper(8, 0, range(8), [1]*8)
    subset = check_upper(8, 0, range(8), [1]*6+[0]*2)
    assert full == Q(32, 7) < subset == Q(26, 5)
    print("Orbit bounds:", cases, "completed alignments and patterns;",
          "size-three exceptions; one-class norms", full, subset)


def labels_for(m, ell, r, exact):
    n = m//2+ell
    blocks = (m-n)//2
    if exact:
        # Designate the last q whole blocks. Pool all other slots.
        q = min(r, blocks)
        if q:
            return [1]*(m-2*q)+[j+2 for j in range(q-1) for _ in range(2)]+[0, 0]
        return [1]*m
    if r == 1:
        return [1]*m
    h = min(r-2, blocks)
    return [1]*n+[j+2 for j in range(h) for _ in range(2)]+[r]*(2*(blocks-h))


def attainment():
    cases = 0
    for m in range(4, 41, 4):
        for ell in range(0, m//2+1, 2):
            n, a = m//2+ell, m//2-ell
            d = Q(m+ell, 2*n)
            direct = n*d*d+n*(1-d)**2/(n-1)+Q(a, 2)
            for r in range(1, m//4+3):
                labels = labels_for(m, ell, r, False)
                value = check_upper(m, ell, range(m), labels)
                if r >= 2:
                    h = min(r-2, a//2)
                    assert value >= n*d*d+Q(a, 4)+Q(h, 2)
                else:
                    assert value >= Q(9*m, 16)
                labels = labels_for(m, ell, r, True)
                q = min(a//2, r)
                assert labels.count(1) == m-2*q and max(labels) <= r
                norm = check_upper(m, ell, range(m), labels)
                pooled, scale = posterior(m, m//2-2*q)
                assert norm == Q(sum(x*x for row in pooled for x in row), scale**2)
                if a//2 <= r:
                    assert norm == direct
                cases += 1
    print("Attainment and saturation checks:", cases)


def pairings(rows):
    if not rows:
        yield ()
        return
    for j in range(1, len(rows)):
        for rest in pairings(rows[1:j]+rows[j+1:]):
            yield ((rows[0], rows[j]),)+rest


def truth_counts(m, ell):
    n = m//2+ell
    out = Counter()
    visible = tuple((i, i+1) for i in range(n, m, 2))
    for rows in combinations(range(n), ell):
        for hidden in pairings(rows):
            for mask in product((0, 1), repeat=m//4):
                pi = list(range(m))
                for switch, (a, b) in zip(mask, hidden+visible):
                    if switch:
                        pi[a], pi[b] = b, a
                out[tuple(pi)] += 1
    return out


def posterior_check():
    cases = 0
    for m in (4, 8, 12):
        for ell in range(0, m//2+1, 2):
            p, scale = posterior(m, ell)
            law = truth_counts(m, ell)
            total = sum(law.values())
            counts = [[0]*m for _ in range(m)]
            for pi, mass in law.items():
                for i, j in enumerate(pi):
                    counts[i][j] += mass
            assert all(scale*counts[i][j] == total*p[i][j]
                       for i in range(m) for j in range(m))
            # Check invariance of the entire conditional law under generators
            # of the allowed shuffles at the finite saturation point.
            labels = labels_for(m, ell, max(1, (m//2-ell)//2), True)
            for x in range(m-1):
                if labels[x] != labels[x+1]:
                    continue
                swap = list(range(m))
                swap[x], swap[x+1] = x+1, x
                choices = [(swap, swap)] if labels[x] else [
                    (swap, range(m)), (range(m), swap)]
                for left, right in choices:
                    for pi, mass in law.items():
                        after = tuple(right[pi[left[i]]] for i in range(m))
                        assert law[after] == mass
                        cases += 1
    print("Posterior means and exact shuffle invariance:", cases, "checks")


def cycles(pi, rho):
    relation = [rho.index(v) for v in pi]
    unseen = set(range(len(pi)))
    while unseen:
        v = next(iter(unseen))
        n = 0
        while v in unseen:
            unseen.remove(v)
            v = relation[v]
            n += 1
        yield n


def moments():
    m = 4
    signs = list(product((-1, 1), repeat=m))
    scores = {p: [prod(4+x[i]*y[p[i]] for i in range(m))
                  for x in signs for y in signs] for p in permutations(range(m))}
    for pi, a in scores.items():
        for rho, b in scores.items():
            moment = Q(sum(x*y for x, y in zip(a, b)), len(a)*4**(2*m))
            assert moment == prod(1+Q(1, 4**(2*n)) for n in cycles(pi, rho))
    print("Cycle factors under the null:", len(scores)**2, "permutation pairs")


def partial_moments():
    """Check paths, alternating cycles and likelihood moments with omissions."""
    m = 3
    all_maps = []
    for n in range(m+1):
        for rows in combinations(range(m), n):
            for cols in permutations(range(m), n):
                all_maps.append(dict(zip(rows, cols)))
    signs = list(product((-1, 1), repeat=m))
    scores = [[4**(m-len(p))*prod(4+x[i]*y[j] for i, j in p.items())
               for x in signs for y in signs] for p in all_maps]
    assert len(scores) == 34
    for a, p in zip(scores, all_maps):
        for b, q in zip(scores, all_maps):
            moment = Q(sum(x*y for x, y in zip(a, b)), len(a)*4**(2*m))
            # Traverse q^{-1}p. Only closed components contribute.
            inv = {v: i for i, v in q.items()}
            relation = {i: inv[j] for i, j in p.items() if j in inv}
            seen = set()
            expected = Q(1)
            for i in p:
                path = set()
                while i in relation and i not in seen:
                    seen.add(i)
                    path.add(i)
                    i = relation[i]
                if i in path:
                    expected *= 1+Q(1, 4**(2*len(path)))
            assert moment == expected
    print("Paths and cycles:", len(scores)**2, "partial matching pairs")


def same_marginals():
    for m in range(4, 21, 4):
        k = m//2
        identity = tuple(range(m))
        reverse = identity[:k]+tuple(i ^ 1 for i in range(k, m))
        laws = [truth_counts(m, 0), Counter([identity, reverse])]
        means = []
        for law, expected in zip(laws, [Q(1, 4*m), Q(1, 16)]):
            total = sum(law.values())
            means.append([[Q(sum(v for p, v in law.items() if p[i] == j), total)
                           for j in range(m)] for i in range(m)])
            overlaps = Counter()
            for p in law:
                for q in law:
                    hits = sum(a == b for a, b in zip(p, q))
                    overlaps[Q(hits, m)] += law[p]*law[q]
            j = sum(u*n for u, n in overlaps.items())/total**2
            v = sum((u-j)**2*n for u, n in overlaps.items())/total**2
            assert j == Q(3, 4) and v == expected
        assert means[0] == means[1]
    print("Independent and shared swaps: identical means, distinct variance for m>4")


def projection():
    """Appendix K. Compare coefficients in two different exact calculations."""
    m = 4
    signs = list(product((-1, 1), repeat=m))
    full, empty = tuple(range(m)), (-1,)*m
    shifted, part = (1, 2, 3, 0), (-1, 2, -1, 0)
    laws = [(full,), (empty,), (full, empty), (part, full, full),
            (shifted, full, empty, part), (full, shifted, (0, 1, 3, 2))]
    h = Q(1, 3)
    for law in laws:
        n = len(law)
        def overlap(b, c):
            return Q(sum(i == j >= 0 for i, j in zip(b, c)), m)
        means = [sum(overlap(b, c) for c in law)/n for b in law]
        j = sum(means)/n
        v = sum((overlap(b, c)-j)**2 for b in law for c in law)/n**2
        r = sum((z-j)**2 for z in means)/n
        assert v-2*r == sum((overlap(b, c)-means[i]-means[k]+j)**2
                           for i, b in enumerate(law)
                           for k, c in enumerate(law))/n**2
        by_columns = by_arrays = Q(0)
        for x in signs:
            vectors = []
            for b in law:
                row = [Q(0)]*m
                for i, k in enumerate(b):
                    if k >= 0:
                        row[k] = Q(x[i], 2)
                vectors.append(row)
            vectors.append([sum(col)/n for col in zip(*vectors)])
            weights = [Q(1, n)]*n+[Q(-1)]
            for w, a in zip(weights, vectors):
                for w2, b in zip(weights, vectors):
                    z = [i*k for i, k in zip(a, b)]
                    by_columns += w*w2*(sum(z)**2-sum(i*i for i in z))/2
            terms = []
            for y in signs:
                coefficients = [Q(0)]*(m+1)
                for w, a in zip(weights, vectors):
                    poly = [Q(1)]+[Q(0)]*m
                    for i, value in enumerate(a):
                        for k in range(i+1, 0, -1):
                            poly[k] += value*y[i]*poly[k-1]
                    for k in range(m+1):
                        coefficients[k] += w*poly[k]
                assert coefficients[:2] == [0, 0]
                by_arrays += coefficients[2]**2
                terms.append(coefficients)
                g = sum(prod(1+h*i*k for i, k in zip(a, y)) for a in vectors[:-1])/n
                t = prod(1+h*i*k for i, k in zip(vectors[-1], y))
                assert sum(c*h**k for k, c in enumerate(coefficients)) == g-t
                # Pointwise triangular discrimination and bounded reward.
                opt = (g-1)/(g+1)
                val = (g-1)**2/(g+1)
                assert val == g*(2*opt-opt**2)-2*opt-opt**2
                assert val == ((t-1)**2/(1+t)+(1-4/(1+t)**2)*(g-t)
                               +4*(g-t)**2/((1+g)*(1+t)**2))
            for i, k in combinations(range(2, m+1), 2):
                assert sum(row[i]*row[k] for row in terms) == 0
        assert by_arrays == by_columns*len(signs)
        assert abs(by_arrays/len(signs)**2-(v-2*r)/2) <= Q(4, m)
    print("Second coefficient and decision identities:", len(laws)*len(signs)**2,
          "law and sign-array combinations")


def matching_summaries():
    """Appendix K.1 at q=4. Integers for all 32 words in each law."""
    universe = range(32)
    masks = [31 ^ (1 << j) ^ (1 << (1+j % 4)) for j in range(1, 5)]

    def char(x, mask):
        return (-1)**((x & mask).bit_count())

    def weights(s):
        return [8 + sum(char(x, a) for a in masks[:-1])
                + s*char(x, masks[-1]) for x in universe]

    def summaries(w):
        assert min(w) > 0 and sum(w) == 256
        # Uniform one and two coordinates imply common one and two edge laws.
        assert all(sum(w[x]*char(x, a) for x in universe) == 0
                   for a in universe if 1 <= a.bit_count() <= 2)
        rel = [sum(w[x]*w[x ^ u]*w[x ^ v] for x in universe)
               for u, v in product(universe, repeat=2)]
        assert sum(rel) == 256**3
        overlap = [sum(w[x]*w[x ^ u] for x, u in product(universe, repeat=2)
                       if u.bit_count() == j) for j in range(6)]
        assert overlap == [2176, 10112, 20224, 20736, 10368, 1920]
        return rel

    plus, minus = weights(1), weights(-1)
    assert plus != minus and summaries(plus) == summaries(minus)
    assert [sum(w[x]*char(x, masks[-1]) for x in universe)
            for w in (plus, minus)] == [32, -32]

    # These rational bounds apply after the analytic derivative estimates.
    d, amp = Q(1, 20), Q(1, 8)
    u, w = d+d**2, 3*d**2+6*d**3+d**4
    low = amp**4*(u-2*w/3)**6/4
    high = 16*amp**4*w*u**4
    assert Q(6, 10**13) < low < high < Q(25, 10**11)
    print("Relative triples agree in 1024 cells. Risk gap bounded by", low, high)


def limits():
    tex = (Path(__file__).resolve().parents[1]/"paper/learning-main.tex").read_text()
    values = [Q(1, 2), Q(9, 16), Q(5, 8), Q(3, 4)]
    percents = [f"{50*erfc(sqrt(j/2)):.2f}" for j in values]
    assert percents == ["23.98", "22.66", "21.46", "19.32"]
    for j, s in zip(values, percents):
        assert "$"+str(j)+"$ & $"+s+r"\%$" in tex
    print("Normal limits at c=1 (%):", *percents)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without optimization to enable assertions")
    geometry()
    attainment()
    posterior_check()
    moments()
    partial_moments()
    same_marginals()
    projection()
    matching_summaries()
    limits()
