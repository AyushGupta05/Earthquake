"""Literal finite experiments for the weak-association and permutation calculations."""
import itertools
import math
import unittest
from collections import Counter
from fractions import Fraction as Q

from experiments import wave_blocks as bl


def fractional_group(p):
    """Quotient invertible 2 by 2 matrices by their constant multiples."""
    elements = set()
    for a, b, c, d in itertools.product(range(p), repeat=4):
        if (a*d-b*c) % p == 0:
            continue
        images = []
        for i in range(p+1):
            x, y = (1, 0) if i == p else (i, 1)
            u = a*x + b*y
            v = (c*x + d*y) % p
            images.append(p if v == 0 else (u*pow(v, -1, p)) % p)
        elements.add(tuple(images))
    return sorted(elements)


def energies(m, kernel):
    """Cross moments of coefficients of the likelihood as a polynomial."""
    totals = Counter()
    fourth = 0
    universe = list(itertools.product(range(len(kernel)), repeat=m))
    maps = list(itertools.permutations(range(m)))
    for x, y in itertools.product(universe, repeat=2):
        sums = [0]*(m+1)
        for pi in maps:
            coeff = [1]+[0]*m
            for i, j in enumerate(pi):
                for s in range(m, 0, -1):
                    coeff[s] += kernel[x[i]][y[j]]*coeff[s-1]
            for i, c in enumerate(coeff):
                sums[i] += c
        score = sum(kernel[i][j] for i in x for j in y)*math.factorial(m-1)
        if score != sums[1]:
            raise ArithmeticError("Wrong linear term")
        fourth += score**4
        for a, b in itertools.product(range(m+1), repeat=2):
            totals[a, b] += sums[a]*sums[b]
    normalizer = len(maps)**2*len(universe)**2
    return ({a: Q(b, normalizer) for a, b in totals.items()},
            Q(fourth, normalizer*len(maps)**2))


def observable_error(m, rho):
    """Conditional sign error using only projected noisy totals."""
    law = bl.levels(m)
    return sum(float(p)*.5*math.erfc(float(rho)*math.sqrt(float(v)/2)) for v, p in law.items())


class LocalLimit(unittest.TestCase):
    def test_expansion_orthogonality_norm_and_fourth_moment(self):
        examples = [((1, -1), (-1, 1)),
                    ((1, -1, 0), (0, 1, -1), (-1, 0, 1))]
        for kernel in examples:
            h = list(itertools.chain.from_iterable(kernel))
            second = Q(sum(x*x for x in h), len(h))
            fourth = Q(sum(x**4 for x in h), len(h))
            for m in (1, 2, 3):
                moments, fourth_score = energies(m, kernel)
                for (i, j), value in moments.items():
                    if i != j:
                        self.assertEqual(value, 0)
                    elif i <= 1 or len(kernel) == 2:
                        self.assertEqual(value, second**i)
                    else:
                        self.assertGreaterEqual(value, 0)
                        self.assertLessEqual(value, second**i)
                self.assertLessEqual(fourth_score, 9*fourth)

    def test_observable_length_moments_and_indexing(self):
        for sizes in ((1,), (2,), (1, 2), (1, 3, 2), (3, 4)):
            direct = Counter()
            for pattern in itertools.product((-1, 1), repeat=2*sum(sizes)):
                where = 0
                mass = Q(0)
                for m in sizes*2:
                    mass += Q(sum(pattern[where:where+m])**2, m)
                    where += m
                direct[mass] += 1
            law = bl.levels(sizes)
            self.assertEqual(law, {k: Q(x, sum(direct.values())) for k, x in direct.items()})
            k = len(sizes)
            self.assertEqual(sum(v*p for v, p in law.items()), 2*k)
            self.assertEqual(sum((v-2*k)**2*p for v, p in law.items()),
                             4*sum(1-Q(1, m) for m in sizes))

    def test_finite_projection_error(self):
        for sizes in ((1, 1, 1), (4, 4, 4), (1, 1, 10), (1, 3, 2, 6)):
            beta = Q(1, 12)
            obs = observable_error(sizes, beta)
            ideal = .5*math.erfc(float(beta)*math.sqrt(len(sizes)))
            rem, spread = bl.projection(sizes, beta)
            self.assertLessEqual(abs(obs-ideal), float(spread)+1e-14)
            self.assertEqual(bl.local_energy(sizes, beta), 2*len(sizes)*beta**2)
            if max(sizes) == 1:
                self.assertEqual(rem+spread, 0)
        self.assertEqual(bl.projection((2, 4), Q(0)), (0, 0))
        for sizes, beta in (((), Q(1, 2)), ((2, 0), 0), ((2,), 1), ((2,), .125)):
            with self.assertRaises(ValueError):
                bl.projection(sizes, beta)

    def test_cycle_integral_from_all_binary_records(self):
        # Each channel outputs a fair bit of reliability 1/2, giving q=1/4.
        for m in (1, 2, 3):
            lists = list(itertools.product(itertools.product((-1, 1), repeat=2), repeat=m))
            maps = list(itertools.permutations(range(m)))
            base = maps[0]
            cross = Counter()
            for x, y in itertools.product(lists, repeat=2):
                def density(pi, t):
                    return math.prod((2+t*x[i][0]*y[j][1])*(2+t*x[i][1]*y[j][0])
                                     for i, j in enumerate(pi))
                pos = density(base, 1)
                for pi in maps:
                    for sign in (-1, 1):
                        cross[pi, sign] += pos*density(pi, sign)
            for (pi, sign), value in cross.items():
                self.assertEqual(Q(value, len(lists)**2*16**m),
                                 bl.moment(bl.cycle_counts(pi), Q(sign, 4)))


class LocalAssignment(unittest.TestCase):
    def test_one_two_and_three_assignments(self):
        for p in (3, 5, 7):
            cyclic = [tuple((i+b) % p for i in range(p)) for b in range(p)]
            linear = [tuple((a*i+b) % p for i in range(p)) for a, b in
                      itertools.product(range(1, p), range(p))]
            for k, maps in enumerate((cyclic, linear, fractional_group(p)), 1):
                n = len(maps[0])
                self.assertEqual(len(maps), math.perm(n, k))
                for d in range(1, k+1):
                    per = len(maps)//math.perm(n, d)
                    self.assertEqual(bl.prescriptions(maps, d), (per, per))
                if k+1 < n:
                    self.assertEqual(bl.prescriptions(maps, k+1)[0], 0)
                for j in range(1, k+1):
                    counts = [bl.cycle_counts(m)[j] for m in maps]
                    for r in range(1, k//j+1):
                        self.assertEqual(sum(math.perm(c, r) for c in counts)*j**r, len(maps))

    def test_marginally_identical_different_global_sign_information(self):
        # Rank-one law K(x,y)=1+theta*x*y/2 on two fair signs.
        m = 7
        cyclic = [tuple((i+b) % m for i in range(m)) for b in range(m)]
        self.assertEqual(bl.prescriptions(cyclic, 1), (1, 1))
        # A full shuffle leaves only counts. The conditional distribution
        # of these counts is the same under every permutation law.
        rows = list(itertools.product((-1, 1), repeat=m))
        complete, partial = Counter(), 0
        for x, y in itertools.product(rows, repeat=2):
            d = 0
            for pi in cyclic:
                hits = sum(a == y[j] for a, j in zip(x, pi, strict=True))
                d += 3**hits - 3**(m-hits)
            partial += abs(d)
            complete[sum(x), sum(y)] += d
        uniform = sum(map(abs, complete.values()))
        self.assertLess(uniform, partial)

    def test_top_levels_and_invalid_maps(self):
        for n in range(2, 20):
            # Coefficients in the binomial truncation in equation (6).
            for h in range(1, n+1):
                for a in range(h, n+1):
                    for c in range(n+1):
                        self.assertLessEqual(math.comb(c, a)*math.perm(n, h),
                                             math.comb(n, a)*math.perm(c, h))
        for p in ((1,), (), (1, 1)):
            with self.assertRaises(ValueError):
                bl.cycle_counts(p)

    def test_finite_separation_certificate(self):
        result = bl.finite_separation()
        self.assertLess(result["error_upper"], Q(113, 10**9))
        self.assertLess(result["info_upper"], Q(16, 1000))
        self.assertGreater(result["dual_excess_lower"], Q(52, 10**6))
        self.assertGreater(result["overall_slack_lower"], Q(2, 10**4))
        self.assertGreater(result["high_slack_lower"], Q(17, 1000))

    def test_tying_training_counts_to_earlier_design(self):
        stats = bl.audit_labels()
        self.assertEqual(len(stats), 10)
        self.assertEqual(stats["cwa", "center"], (945, 716, 539))
        self.assertEqual(stats["cwa", "temporal"], (945, 472, 234))
        self.assertEqual(stats["geofon", "center"], (150, 150, 150))
        self.assertEqual(stats["stead", "center"], (26, 24, 22))
        self.assertEqual(stats["instance", "center"], (67, 48, 37))
        self.assertEqual(bl.projection_table().encode("ascii"), bl.RESULT.read_bytes())


if __name__ == "__main__":
    unittest.main()
