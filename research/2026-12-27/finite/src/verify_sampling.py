"""Exhaust very small laws and oracle transcripts. No datasets or trial draws."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, fsum, prod, sqrt

import numpy as np

from directional import best
from oracle import approximate, marks, summary
from sampling import _selection

TOL = 2e-11


def _edges(s):
    return frozenset((i, j) for i, j in enumerate(s) if j >= 0)


def _states(m):
    return [s for s in product(range(-1, m), repeat=m)
            if len({j for j in s if j >= 0}) == len(_edges(s))]


def _laws(m):
    states = _states(m)
    for s in states:
        yield (s,), (1.,)
    for pair in combinations(states, 2):
        for w in (.125, .5, .875):
            yield pair, (w, 1-w)


def _moment_check(m, states, weights, p, s, d):
    # For a centered rank-one sign law, endpoint sets are the exact
    # orthogonal coordinates of the mixed likelihood.
    mark = marks(p)
    z2 = fsum(p[~mark]**2)
    row = fsum(p[i, j]*p[i].sum() for i, j in zip(*np.nonzero(~mark)))
    assert z2 <= 4*d*d+TOL and row <= 8*m*d*d+TOL
    diff = defaultdict(float)
    gap = 0.
    for state, mass in zip(states, weights):
        e = _edges(state)
        kept = sum(int(mark[u]) for u in e)
        gap += mass*abs(sqrt(kept)-s)
        for size in range(1, len(e)+1):
            for subset in combinations(e, size):
                if any(not mark[u] for u in subset):
                    diff[tuple(map(frozenset, zip(*subset)))] += mass
    assert gap <= 16*d+TOL
    r = .8/m
    norm2 = fsum(mass**2*r**len(left) for (left, _), mass in diff.items())
    assert norm2 <= (1+r)**m*r*(z2+r*row)+TOL


class Order:
    def __init__(self, perm):
        self.perm = perm

    def permutation(self, n):
        return np.array([i for i in self.perm if i < n], dtype=int)


@lru_cache(None)
def _actions(transcript, k, full):
    # Filtering a uniform permutation gives a uniform order at every k.
    samples = np.array(transcript)
    freq = Counter()
    for perm in permutations(range(samples.shape[1])):
        x, y = _selection(samples, k, full, Order(perm))
        assert len(set(x)) == len(set(y)) == len(x) == len(y)
        if k is not None:
            assert len(x) == k
        freq[tuple(sorted(zip(x, y)))] += 1
    return tuple((action, n/sum(freq.values())) for action, n in freq.items())


def _menu_check(m, states, weights, p, d):
    eta = .1/sqrt(m)
    top = -10
    for k in range(m+1):
        a = 1+1j*eta/sqrt(k or 1)
        for core in combinations(tuple(np.ndindex(p.shape)), k):
            value = fsum(w*(2*(a**len(_edges(st).intersection(core))).imag-(a**k).imag)
                         for st, w in zip(states, weights))
            if value > top:
                top, winner = value, core
    # Water filling by bisection, independently of capped_value.
    k = len(winner)
    tail = p.copy()
    for edge in winner:
        tail[edge] = 0.
    lo, hi = 0., float(m+1)
    cap = 1/sqrt(k or 1)
    for _ in range(60):
        mid = (lo+hi)/2
        if (np.minimum(tail/mid, cap)**2).sum() > 1:
            lo = mid
        else:
            hi = mid
    z = np.minimum(tail/hi, cap)/5
    for edge in winner:
        z[edge] = cap
    value = fsum(w*prod((1+1j*eta*z[e] for e in _edges(st)), start=1j**0).imag
                 for st, w in zip(states, weights))
    assert value-top >= .095*eta*d-TOL

def _check(m, states, weights, totals):
    p = np.zeros((m, m))
    for st, w in zip(states, weights):
        for edge in _edges(st):
            p[edge] += w
    s, d, majority, cover = summary(p)
    assert abs(s-sqrt(majority)) <= 10*d+TOL
    assert cover <= 2*sqrt(m)*d+TOL
    _moment_check(m, states, weights, p, s, d)
    _menu_check(m, states, weights, p, d)
    totals['matching laws'] += 1

    @lru_cache(None)
    def amounts(action):
        left = {i for i, _ in action}
        right = {j for _, j in action}
        x = fsum(1-p[e] for e in action)
        y = fsum(p[i, j] for i, j in np.ndindex(p.shape) if i not in left and j not in right)
        k = len(action)
        return x, y, x/sqrt(k or 1)+y/(m-k or 1)

    opt = []
    for k in range(m+1):
        score, a, b = best(p, k)
        x, y, g = amounts(tuple(zip(a, b)))
        assert abs(score-g) < TOL
        opt.append((x, y, g))
        approx, a, b = approximate(p, k)
        assert score-TOL <= approx <= 7*score+TOL
        assert abs(amounts(tuple(zip(a, b)))[2]-approx) <= TOL
        totals['quotas against enumeration'] += 1
    for k, n in product(range(m+1), repeat=2):
        assert abs(opt[k][2]-opt[n][2]) <= 6*abs(sqrt(k)-sqrt(n))+TOL
    assert cover <= 8*min(cost for _, _, cost in opt)+TOL
    assert opt[majority][2] <= 24*d + cover+TOL
    is_full = all(min(row) >= 0 for row in states)
    if is_full:
        assert cover <= 16*d+TOL
    for full in ([False, True] if is_full else [False]):
        for t in (1, 2, 3, 4):
            gaps = np.zeros(m+1)
            adaptive = 0.
            for indices in product(range(len(states)), repeat=t):
                seq = tuple(states[i] for i in indices)
                weight = prod(weights[i] for i in indices)
                for k in range(m+1):
                    for action, prob in _actions(seq, k, full):
                        gaps[k] += weight*prob*amounts(action)[2]
                for action, prob in _actions(seq, None, full):
                    adaptive += weight*prob*amounts(action)[2]
                totals['weighted transcripts'] += 1
            for k in range(m+1):
                h = m-k
                ratio = sqrt(k)/h if k*h else 1.
                # Conservative analytical bounds, not fitted constants.
                factor = 100*(1+max(ratio, 1/ratio)/t)
                assert gaps[k] <= factor*opt[k][2]+TOL
                if full:
                    assert gaps[k] <= 100*(1+sqrt(k))*opt[k][2]+TOL
            factor = m if t == 1 else 1+sqrt(m)/t
            assert adaptive <= 1000*factor*(d+cover)+TOL
            if full:
                assert adaptive <= 100*(sqrt(m) if t == 1 else 1)*d+TOL
            totals['integrated routing comparisons'] += m+2


def _majority(totals):
    # Enumerate correctness with r genuine and k-r fair labels.
    for k in range(1, 32, 2):
        eta = .1/sqrt(2*k)
        prob = (.5 + eta/2)
        prior = None
        for genuine in range(k+1):
            win = fsum(comb(genuine, i)*prob**i*(1-prob)**(genuine-i)
                       * comb(k-genuine, j)*.5**(k-genuine)
                       for i in range(genuine+1) for j in range(k-genuine+1)
                       if 2*(i+j) > k)
            if prior is not None:
                bound = eta/2*comb(k-1, (k-1)//2)*.5**(k-1)*(1-eta**2)**((k-1)/2)
                assert win-prior >= bound-TOL
                totals['majority increments'] += 1
            prior = win


def verify():
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    totals = Counter()
    for m in range(1, 4):
        for states, weights in _laws(m):
            _check(m, states, weights, totals)
        _actions.cache_clear()
    _majority(totals)
    for name, n in totals.items():
        print(name, n)


if __name__ == '__main__':
    verify()

