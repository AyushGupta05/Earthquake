"""Deterministic independent checks for the sign and squared-error paper.

Run with assertions enabled. All inputs are synthetic mathematical objects.
The polynomial checks use integer coefficients and the prior uses Fractions.
Neither these checks nor the finite example prove the asymptotic theorems.
"""
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, factorial
from pathlib import Path
from unittest.mock import patch

import numpy as np

import exact_learning as ex
import exact_release as release
import flagged as flags
from learning import integer_weights


def crosscheck_table():
    # Enumerate ordered ballots and right and left arrays directly. The other
    # implementation uses histograms and generates values via linked products.
    maps = np.array([[(i+j) % 4 for i in range(4)] for j in range(4)])
    match = np.eye(4, dtype=np.int64)[maps]
    signs = np.array(list(product((-1, 1), repeat=4)), dtype=np.int64)
    cross = np.array([np.outer(x, y) for x in signs for y in signs])
    scale = 384
    clean = signs.sum(axis=1)*scale
    rules = dict(reference=[0]*5, raw=[0, 96, 192, 288, 384],
                 majority=[0, 0, 0, 384, 384], unanimous=[0]*4+[384],
                 nonlinear=[0, 1, 16, 96, 384])
    table = (Path(__file__).resolve().parents[1]/"paper/learning-checks.tex")
    text = table.read_text(encoding="utf-8").replace("$", "")

    def decimal(value):
        v = Decimal(value.numerator)/Decimal(value.denominator)
        return format(v.quantize(Decimal(".0001"), rounding=ROUND_HALF_UP), "f").replace("0.", ".")

    for j in range(1, 5):
        ballots = np.array(list(product(range(j), repeat=4)))
        results = []
        for name, w in rules.items():
            scores = np.array(w)[match[ballots].sum(axis=1)]
            predicted = signs @ scores
            extra = scores.reshape(-1, 16) @ cross.reshape(-1, 16).T
            square, errors = 0, []
            for truth in match[:j]:
                actual = scale*(signs @ truth)
                square += int(((predicted-actual)**2-actual**2).sum())
            for theta in (-1, 1):
                risk = 0
                for truth in match[:j]:
                    mass = np.prod(4+theta*cross[:, truth.astype(bool)], axis=1)
                    assert mass.sum() == 16*8**4
                    for base, products in zip(clean, signs):
                        bad = np.clip(scale-theta*(extra+base), 0, 2*scale)
                        risk += int((bad @ mass).sum())*int(np.prod(4+theta*products))
                # This unreduced numerator is bounded by 768*16*8^8*4^5.
                errors.append(Q(risk, 2*scale*j*len(ballots)*16*8**8))
            pair = errors[0], Q(square, scale**2*j*len(ballots)*16*8)
            assert errors[0] == errors[1] and pair == ex.exact(j, name)
            if name != "reference":
                results.append(pair)
        cells = [decimal(pair[i]) for i in (0, 1) for pair in results]
        assert str(j)+"&"+"&".join(cells) in text
    print("Reproduced 20 exact risk pairs, both signs and the printed table.")


def polynomials():
    def expand(poly, i, j, w):
        # Add w*p^i*(1-p)^j in ordinary powers of p.
        for k in range(j+1):
            poly[i+k] += (-1)**k*comb(j, k)*w

    counts = Counter()
    for t in range(2, 71):
        for m in (2, 101, 10**20+19):
            h = 384*t*m**3
            for cap in (None, m//2, m//5, 1):
                if cap is None:
                    mode, a, z, den, r = "direct", 12, 1, 1, t
                    D = [comb(t, j) for j in range(t+1)]
                    grid, w = integer_weights(t, m)
                    assert grid == h
                else:
                    d = flags._jump(m, t, cap)
                    if d == t:
                        continue
                    r = t-d
                    w = [0]+[flags._weight(t, d, j, h) for j in range(1, min(t-1, r)+1)]
                    if d:
                        mode, a, z, den = "sparse", 2, 8, m*r
                        D = [0]+[cap*comb(t-1, j-1) for j in range(1, r+1)]
                        assert 16*t*w[-1] == h
                    else:
                        mode, a, z, den = "binary", 12, 1, 2**(t-1)
                        D = [0]+[2**(j-1)*comb(t-1, j-1) for j in range(1, t+1)]
                        w.append(h)
                # Multiply both sides by 8*den*H^2. a encodes eight
                # times the coefficient of p in the relevant credit bound.
                lhs, rhs = [0]*(t+2), [0]*(t+2)
                for j in range(1, r+1):
                    expand(lhs, j, t-j, 8*D[j]*w[j]**2)
                    expand(lhs, j+1, t-j, -a*D[j]*w[j]*h)
                    if j == r:
                        break
                    residual = z*D[j+1]*w[j+1]**2-D[j]*w[j]*h
                    assert 0 <= residual < D[j]*h
                    interior = D[j]*w[j]*(8*w[j]+(8//z-a)*h)
                    assert interior <= 0
                    envelope = comb(t, j) if cap is None else comb(t-1, j-1)
                    assert D[j] <= den*envelope
                    expand(rhs, j+1, t-j, interior+(8//z)*residual)
                tail = D[r]*w[r]*(8*w[r]-a*h)
                assert tail <= 0
                if mode == "sparse":
                    assert -tail >= 4*den*h*h
                expand(rhs, r+1, t-r, tail)
                expand(rhs, 1, t, 8*D[1]*w[1]**2)
                assert lhs == rhs
                counts[mode] += 1
    print("Polynomial grids through 70 draws", dict(counts))


def sparse_prior():
    count = 0
    for r, d, rho in product(range(3, 9), (1, 2, 4), (Q(1, 4), Q(49, 100))):
        t = r+d
        b = (32*t)**(d+2)  # Tests the algebra only, not a decision constant.
        w = (1-rho)**d
        e = [2**(i+1)-2-i for i in range(r+1)]
        f = [e[r-1]-e[r-j] for j in range(r+1)]
        top = Q(1, b**f[r])
        atoms = {rho: top/rho**r}
        for j in range(2, r):
            slope = f[j+1]-f[j]
            atoms[Q(1, b**slope)] = w/b**(f[j]-j*slope)
        atoms[Q(0)] = 1-sum(atoms.values())
        assert atoms[0] >= Q(1, 2)

        def moment(j, i=0):
            return sum(mass*q**j*(1-q)**i for q, mass in atoms.items())
        a = [moment(j, t-j) for j in range(t+1)]
        v = [moment(j+1, t-j) for j in range(t+1)]
        assert sum(comb(t, j)*a[j] for j in range(t+1)) == 1
        assert a[t] >= top*rho**d and v[t] <= rho*a[t]
        for j in range(2, r+1):
            assert moment(j) <= Q(4, b**f[j]) and a[j] >= 3*w/(4*b**f[j])
        gain = t*v[1]**2/(a[0]+t*a[1])
        gain += sum(comb(t, j)*v[j]**2/a[j] for j in range(2, r))
        assert gain <= 64*top*t**(d+1)/(w*b)
        for i in range(1, d+1):
            assert a[t-i] <= 4*a[t]*((1-rho)/rho)**i
        count += 1
    print("Exact sparse-prior checks", count)


def prior_geometry():
    """Check all-marked and pooled branches independently on small permutations."""
    blocks = 0
    for n in range(4, 9):
        for l in range(2, min(5, n-1)+1):
            counts = Counter()
            for subset in combinations(range(n), l):
                for image in permutations(subset):
                    mapping = list(range(n))
                    for i, j in zip(subset, image):
                        mapping[i] = j
                    counts[tuple(mapping)] += 1
            assert sum(counts.values()) == comb(n, l)*factorial(l)
            hits = 0
            for mapping in permutations(range(n)):
                fixed = sum(i == j for i, j in enumerate(mapping))
                # On the fresh uniform branch, all maps moving equally
                # many positions have the same number of completions.
                assert counts[mapping] == comb(fixed, n-l)
                hits += fixed*counts[mapping]
            assert hits == (n-l+1)*sum(counts.values())
            blocks += 1

    # Full conditional enumeration on H. Uniform prior on two possible q
    # values, uniform prior on the fixed permutation. Sample marks are latent.
    l, t = 3, 3
    maps = list(permutations(range(l)))
    d = len(maps)
    masses = Counter()
    posterior = {}
    for a in (1, 2):  # q = a / 6
        for fav in range(d):
            for mask in range((1 << t)-1):
                marks = tuple(i for i in range(t) if mask & (1 << i))
                j = len(marks)
                mass = (a*d)**j*(6-a)**(t-j)
                for rest in product(range(d), repeat=t-j):
                    noise = iter(rest)
                    sample = tuple(fav if i in marks else next(noise) for i in range(t))
                    obs = (sample, marks if j >= 2 else ())
                    masses[obs] += mass
                    vals = posterior.setdefault(obs, [0]*(l*l))
                    # l*6 times the difference from uniform in each cell.
                    for row, col in enumerate(maps[fav]):
                        for k in range(l):
                            vals[row*l+k] += mass*a*(l*(k == col)-1)
    denominator = 2*d*(6*d)**t
    moment = lambda j, k: sum(Q(a**j*(6-a)**k, 2*6**(j+k)) for a in (1, 2))
    A = [moment(j, t-j) for j in range(t+1)]
    B = [moment(j+1, t-j) for j in range(t+1)]
    assert Q(sum(masses.values()), denominator) == 1-A[t]
    actual = sum(Q(sum(x*x for x in vec), masses[obs])
                 for obs, vec in posterior.items()) / ((l*6)**2*denominator*(l-1))
    expected = t*B[1]**2/(A[0]+t*A[1])
    expected += sum(comb(t, j)*B[j]**2/A[j] for j in range(2, t))
    assert actual == expected
    print("Hidden subsets", blocks, "dimensions and", len(masses), "augmented histories")


def shortfall_constants():
    """Sanity checks for conditional costs and a discrete circle analogue."""
    threshold, price = Q(7, 16), Q(1, 128)
    assert price**2-price/(28*4) == -Q(1, 114688)
    assert 4**16 < 28**7
    assert Q(48, 100)**2-Q(225, 1000) == Q(27, 5000)
    assert Q(45, 100) - threshold == Q(1, 80)
    # One circle, with H endpoints represented by P consecutive sites.
    # The integer shortening law puts half at zero and half uniform on 1..P.
    checked = 0
    for p in range(3, 25):
        for size in (2*p+1, 2*p+p//2, 3*p):
            fixed = set(range(p))
            prior = Counter()
            lengths = Counter()
            for loss in range(p+1):
                for start in range(size):
                    arc = {(start+j) % size for j in range(p-loss)}
                    key = frozenset(arc & fixed)
                    mass = p if loss == 0 else 1
                    prior[key] += mass
                    lengths[key] += mass*loss
                    assert p-len(key) >= min(p, start, size-start)
            for key, mass in prior.items():
                d = p-len(key)
                assert 4*p*lengths[key] >= d*d*mass
                checked += 1
    print("Conditional constants and", checked, "discrete intersection classes")


def release_check():
    """Route every ordered draw pattern through the actual service and decoder."""
    rng = np.random.default_rng(11)
    counts = Counter()
    # Enumerate the 128 tickets once for each level multiplicity.
    by_level = Counter()
    for ticket in range(128):
        with patch("flagged._below", return_value=ticket):
            by_level[flags._level(8, 0, rng)] += 1
    values = np.arange(16)
    for pattern in product((0, 1), repeat=8):
        draws = np.tile(values, (8, 1))
        draws[np.array(pattern) == 0, 8:] = -1
        for j, tickets in by_level.items():
            with patch("flagged._level", return_value=j):
                out = flags.flagged_file(values, values, draws, rng)
            s = out.count-8
            assert 0 <= s <= 8
            assert sorted(out.left) == sorted(out.right) == list(values)
            assert np.array_equal(out.left[:out.count], out.right[:out.count])
            if s < 8:
                assert np.array_equal(out.secondary, out.left[:out.count] >= 8)
            else:
                assert not out.secondary.any()
            counts[s] += tickets*2**pattern.count(0)
    masses = [Q(counts[s], 128*3**8) for s in range(9)]
    assert tuple(masses) == release.retained()
    h = 12582912
    numerators = [0, 0, 0, 0, 317, 44720, 684784, 3595117, h]
    errors = []
    for theta in (-1, 1):
        loss = Q(0)
        for s in range(9):
            x = np.ones(16)
            field = np.array([False]*8+[s < 8]*s)
            for i in range(9):
                for j in range(s+1):
                    y = np.array([1]*i+[-1]*(8-i)+[1]*j+[-1]*(s-j)+[1]*(8-s))
                    sample = flags.FlaggedFile(8+s, x, y, field)
                    score = (2*i-8)*h+(2*j-s)*numerators[s]
                    boundary = min(2*h, max(0, h+score))
                    for ticket in (boundary-1, boundary):
                        if 0 <= ticket < 2*h:
                            with patch("flagged._below", return_value=ticket):
                                assert flags.flagged_vote(sample, 8, rng) == (1 if ticket < boundary else -1)
                    bad = 2*h-boundary if theta > 0 else boundary
                    def mass(n, k):
                        return Q(comb(n, k)*(4+theta)**k*(4-theta)**(n-k), 8**n)
                    p = mass(8, i)*(mass(s, j)+2*Q(comb(s, j), 2**s))/3
                    loss += masses[s]*p*bad/(2*h)
        errors.append(loss)
    assert errors[0] == errors[1] == release.votes(1)["flagged"]
    print("Rounded binary release, 256 ordered ballots and 128 level tickets, both signs.")


def decoder_support():
    rng = np.random.default_rng(37)
    accepted = rejected = 0
    for m, t, cap in [(2, 8, 1), (8, 8, 4), (16, 8, 8), (17, 8, 17), (28, 7, 14),
                      (32, 8, 16), (45, 12, 0), (100, 19, 49), (71, 27, 1), (100, 22, 21)]:
        d = flags._jump(m, t, cap)
        for p in range((m+1)//2, m+1):
            feasible = {0}
            for j in range(1, min(t-d, t-1)+1):
                for pool in range(t, min(cap, m-p)+1):
                    feasible.add(max(q for q in range(pool+1) if q % t == j))
            for b in range(m-p+1):
                code = np.array([False]*p+[True]*b)
                file = flags.FlaggedFile(p+b, np.ones(m), np.ones(m), code)
                try:
                    answer = flags.flagged_vote(file, t, rng, cap=cap)
                except ValueError:
                    assert b not in feasible
                    rejected += 1
                else:
                    assert answer == 1 and b in feasible
                    accepted += 1
    print("Decoder support", accepted, "accepted,", rejected, "rejected")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without optimization to enable assertions")
    crosscheck_table()
    polynomials()
    sparse_prior()
    decoder_support()
    release_check()
    prior_geometry()
    shortfall_constants()
