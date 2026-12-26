"""Independent arithmetic checks for the constructed populations and bounds."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, product
from math import comb, fsum, prod
import unittest

from scipy.stats import binom

from experiments import correction_bounds as b


A, B = (2, 0, 0, 2), (0, 2, 2, 0)
GOAL = Q(3, 40)


def integral(lo, hi, v):
    """Integrate |y-v| for a uniform variable, using its antiderivative."""
    return ((hi - v) * abs(hi - v) - (lo - v) * abs(lo - v)) / (2 * (hi - lo))


def signed_walk(n, p):
    """Count each signed position. High observations never produce errors."""
    d = 24 * p.denominator
    u = p.numerator
    counts = {0: 1}
    for _ in range(n):
        after = defaultdict(int)
        for index, count in counts.items():
            after[index + 1] += count * 7 * u
            after[index - 1] += count * 31 * u
            after[index] += count * (d - 62 * u)
        counts = after
    return Q(counts[0] + 2 * sum(v for j, v in counts.items() if j > 0), 2 * d ** n)


def mixed_binomial(n, p):
    """Independent calculation conditional on no high observation."""
    js = list(range(n + 1))
    weights = binom.pmf(js, n, 19 * p / (12 * (1 - p)))
    half = [j // 2 for j in js]
    up = binom.sf(half, js, 7 / 38)
    ties = binom.pmf(half, js, 7 / 38)
    return (1 - p) ** n * fsum(
        w * (v + (tie / 2 if j % 2 == 0 else 0))
        for j, w, v, tie in zip(js, weights, up, ties, strict=True)
    )


def vertices(k, equations):
    """Enumerate a small cube section by fixing K-rank coordinates to ±1."""
    rank = len(equations)
    for free in combinations(range(k), rank):
        fixed = sorted(set(range(k)) - set(free))
        for signs in product((-1, 1), repeat=k - rank):
            u = [Q(0)] * k
            for i, s in zip(fixed, signs, strict=True):
                u[i] = Q(s)
            rows = [[Q(row[i]) for i in free] + [-sum(x * y for x, y in zip(row, u, strict=True))]
                    for row in equations]
            for j in range(rank):
                pivot = next((h for h in range(j, rank) if rows[h][j]), None)
                if pivot is None:
                    break
                rows[j], rows[pivot] = rows[pivot], rows[j]
                rows[j] = [v / rows[j][j] for v in rows[j]]
                for h in range(rank):
                    if h != j:
                        rows[h] = [x - rows[h][j] * y
                                   for x, y in zip(rows[h], rows[j], strict=True)]
            else:
                for i, r in zip(free, rows, strict=True):
                    u[i] = r[-1]
                if max(map(abs, u)) <= 1:
                    yield tuple(u)


def histograms():
    for k in range(2, 11):
        for row in combinations_with_replacement(range(6), k):
            if sum(row) == 2 * k and 4 * (k - row.count(0)) <= 3 * k:
                yield tuple(Q(x, 2) for x in row)


class PriceAndTesting(unittest.TestCase):
    def test_integrate_all_components(self):
        for a in (A, B, (Q(5, 2), 0, Q(1, 2)), (1, 1)):
            for j in range(11):
                q = tuple(Q((j + i) % 11, 10) for i in range(len(a)))
                ordinary = high = 0
                for x, v in zip(a, q, strict=True):
                    for mass, (lo, hi) in zip((x, Q(1, 6), Q(5, 2) - x),
                                              ((1, 2), (-1, 1), (-1, 0)), strict=True):
                        change = mass * (integral(lo, hi, v) - integral(lo, hi, Q(0)))
                        ordinary += change
                        if lo == 1:
                            high -= change
                self.assertEqual(b.outcomes(a, q), (ordinary / len(a), high / len(a)))

    def test_same_blends_opposite_decisions_and_price(self):
        for a, other in ((A, B), (B, A), ((2, 0), (0, 2))):
            q = [int(x > 0) for x in a]
            self.assertEqual(b.outcomes(a, q), (-Q(17, 24), 1))
            self.assertEqual(b.outcomes(other, q), (Q(31, 24), 0))
            for g in (0, GOAL, Q(1, 2), 1):
                self.assertEqual(b.outcomes(a, [g] * len(a)), (b.price(g), g))
            for q in product((0, GOAL, Q(1, 2), 1), repeat=len(a)):
                d, r = b.outcomes(a, q)
                e, s = b.outcomes(other, q)
                self.assertGreaterEqual(max(d, e), b.price(min(r, s)))
                self.assertEqual(max(d, e) <= 0, sum(q) == 0)
        self.assertEqual(b.price(GOAL), Q(243, 6400))
        for j in range(101):
            s = Q(j, 100)
            q = [v * s / 5 for v in range(1, 5)]
            for a in (A, B):
                self.assertEqual(b.outcomes(a, q), (s / 4 + s * s / 40, s / 2))

    def test_top_equality_and_no_saving_at_two(self):
        for top in (1, Q(5, 4), Q(1250001, 1000000), 2):
            a = (2 - top, top)
            d, g = b.outcomes(a, b.top_move(a))
            self.assertEqual(d < 0 and g > 0, top > Q(5, 4))
            if top <= Q(5, 4):
                self.assertEqual((d, g), (0, 0))
        with self.assertRaises(ValueError):
            b.top_move((2, 0))

    def test_integer_probability_and_exact_crossing(self):
        for p in (Q(1, 1000), Q(7, 50), Q(1, 3)):
            for n in range(16):
                self.assertEqual(b.exact_failure(n, p), signed_walk(n, p))
        risks = []
        for n in (1151, 1320, 1321, 1400):
            risk = b.exact_failure(n)
            self.assertAlmostEqual(float(risk), mixed_binomial(n, .001), delta=1e-13)
            risks.append(risk)
        self.assertEqual(risks, sorted(risks, reverse=True))
        self.assertGreater(risks[1], Q(1, 20))
        self.assertLess(risks[2], Q(1, 20))
        for n, p in ((-1, Q(1, 5)), (1, 0), (1, Q(1, 2))):
            with self.assertRaises(ValueError):
                b.exact_failure(n, p)


class Information(unittest.TestCase):
    def test_balanced_vertex_on_small_sections(self):
        # The rows include the known sum. The last case needs three extra
        # directions, past the one allowed by the earlier sufficient condition.
        for k in range(2, 9):
            for rank in range(1, min(k, 5)):
                rows = [[i ** j for i in range(k)] for j in range(rank)]
                d = k - rank
                u = next(v for v in vertices(k, rows)
                         if min(v.count(-1), v.count(1)) >= d // 2)
                for r in rows:
                    self.assertEqual(sum(x * t for x, t in zip(u, r, strict=True)), 0)
                self.assertGreaterEqual(u.count(1) + u.count(-1), d)
                for sign in (-1, 1):
                    a = tuple(1 + sign * v for v in u)
                    if d // 2 >= (k + 3) // 4:
                        loss, gain = b.outcomes(a, [int(x > 0) for x in a])
                        self.assertEqual(gain, 1)
                        self.assertLessEqual(loss, -Q(1, 16))
                    self.assertEqual(b.outcomes(a, [GOAL] * k), (b.price(GOAL), GOAL))

    def test_central_transcript_preserves_adaptive_answers(self):
        # The next query depends on the preceding answer. An adversarial
        # pair preserves each answer in sequence, including a redundant row.
        def transcript(a):
            x = a[0] + a[3]
            y = a[1] + x * a[2]
            return x, y, (x + y) * (a[0] + a[3])

        rows = [[1] * 8, [1, 0, 0, 1, 0, 0, 0, 0], [0, 1, 2, 0, 0, 0, 0, 0]]
        u = next(v for v in vertices(8, rows) if min(v.count(-1), v.count(1)) >= 2)
        for s in (-1, 1):
            a = tuple(1 + s * v for v in u)
            self.assertEqual(transcript(a), transcript([1] * 8))
            self.assertLessEqual(sum(x > 0 for x in a), 6)

    def test_rounded_witness_beats_every_message_in_a_codebook(self):
        rows = [[1] * 12, list(range(12)), [i ** 3 for i in range(12)]]
        u = next(v for v in vertices(12, rows) if v.count(-1) >= 5 and
                 any((x * 8).denominator != 1 for x in v))
        a = b.rounded_null(u)
        self.assertEqual(sum(a), 12)
        for x, y in zip(a, u, strict=True):
            self.assertLessEqual(abs(x - 1 - y), Q(1, 8))
            self.assertEqual((x * 8).denominator, 1)
            if y == -1:
                self.assertEqual(x, 0)
        for row in rows[1:]:
            q = [Q(t, max(row)) for t in row]
            loss, gain = b.outcomes(a, q)
            self.assertLessEqual(gain, Q(9, 8) * sum(q) / 12)
            self.assertGreaterEqual(loss, sum(q) / 48)

    def test_paired_prior_and_no_hits(self):
        for k in range(2, 10):
            q = tuple(Q((i + 1) % 3, 2) for i in range(k))
            mu = sum(q) / k
            outcomes = []
            for signs in product((-1, 1), repeat=k // 2):
                a = [v for s in signs for v in (1 + s, 1 - s)] + [1] * (k % 2)
                d, g = b.outcomes(a, q)
                outcomes.append(g - mu)
                if d <= 0 and g >= GOAL:
                    self.assertGreaterEqual(g - mu, max(GOAL - mu, mu / 4))
            self.assertEqual(sum(outcomes), 0)
            self.assertLessEqual(sum(x ** 2 for x in outcomes) / len(outcomes), mu / k)
        for k in range(10, 101):
            n, r = k // 10, (k + 1) // 2
            self.assertGreaterEqual(Q(comb(k - n, r), comb(k, r)), Q(1, 4) ** n)
            self.assertLessEqual(Q(k, k - n), Q(10, 9))

    def test_noisy_flags_and_public_partition(self):
        cases = list(histograms())
        self.assertGreater(len(cases), 50)
        cases.append([0] * 299 + [Q(163, 125)] * 875 + [Q(5, 2)] * 22)
        for a in cases:
            k = len(a)
            for bias in (-Q(1, 240), Q(1, 240)):
                z = [x + bias for x in a]
                small = Q(1, 512)
                mask = b.flags(a, small, z)
                self.assertGreaterEqual(64 * sum(mask), k)
                if k == 1196 and bias < 0:
                    self.assertEqual(sum(mask), 22)
                weight = 0
                for block, good in b.good_blocks(mask, small):
                    if good:
                        weight += len(block)
                        q = [x if i in block else 0 for i, x in enumerate(mask)]
                        d, g = b.outcomes(a, q)
                        self.assertLess(d, 0)
                        self.assertGreaterEqual(g, small)
                self.assertGreaterEqual(127 * weight, k)
                d, g = b.outcomes(a, b.flags(a, GOAL, z))
                self.assertLessEqual(d, -Q(1, 16))
                self.assertGreaterEqual(g, Q(1, 2))
            d, g = b.outcomes(a, b.flags(a, 1))
            self.assertLessEqual(d, -Q(1, 16))
            self.assertEqual(g, 1)


class Sampling(unittest.TestCase):
    def test_hit_probabilities_by_enumerating_batches(self):
        for a in (A, (Q(1, 2), 0, Q(5, 2)), (1, 1), (1, 1, 2, 0)):
            k = len(a)
            for m in range(1, k + 1):
                value = [Q(i - 1) for i in range(k)]
                total = 0
                for row in product(range(k), repeat=m):
                    q = b.visits(row, k, m)
                    total += prod(Q(a[i], k) for i in row) * sum(
                        x * y for x, y in zip(value, q, strict=True))
                self.assertEqual(b.expected(a, m, value), total)
        self.assertEqual(b.visits([0, 0, 1, 2], 3, 2), (Q(1, 2),) * 3)

    def test_margins_and_reversal(self):
        def costs(a):
            return [Q(31, 12) - 2 * x for x in a]

        self.assertTrue(b.aligned(A, costs(A), A))
        self.assertFalse(b.aligned(A, costs(B), B))
        self.assertFalse(b.aligned(A, costs(A), B))
        self.assertFalse(b.aligned(A, costs(B), A))
        a = (2, 2, 0, 0)
        c, r = (1, -2, 1, 1), (1, 3, 0, 0)
        self.assertTrue(b.aligned(a, c, r))
        self.assertTrue(b.aligned(a, (-2, 1, 1, 1), (3, 1, 0, 0)))
        self.assertFalse(b.aligned((Q(5, 2), Q(3, 2), 0, 0), c, r))
        cases = [(a, c, r)] + [(v, costs(v), v) for v in histograms()]
        for a, c, r in cases:
            self.assertTrue(b.aligned(a, c, r))
            for m in range(1, len(a) + 1):
                self.assertLessEqual(b.expected(a, m, c), -Q(m, 42))
                self.assertGreaterEqual(b.expected(a, m, r), Q(m, 2))

    def test_prefix_cutoff_and_all_environment_bound(self):
        # The constant and the strict comparison at 1/128 matter.
        tiny = Q(1, 128)
        a = (2 - tiny, tiny)
        c, r = (-Q(1, 4), 3), (2, -3)
        self.assertTrue(b.aligned(a, c, r, ignore_small=True))
        self.assertFalse(b.aligned(a, c, r))
        self.assertFalse(b.aligned((2 - 2 * tiny, 2 * tiny), c, r, ignore_small=True))
        self.assertFalse(b.aligned(a, (-Q(1, 5), 3), r, ignore_small=True))
        for m in (1, 2):
            self.assertLessEqual(b.expected(a, m, c), -Q(m, 42))
            self.assertGreaterEqual(b.expected(a, m, r), Q(m, 2))
        for k in range(2, 9):
            limit = 2 ** (k - 1)
            full = b.design(k, GOAL, Q(1, 20), limit)
            self.assertEqual(full, b.design(k, GOAL, Q(1, 20), 10 ** 100))
            self.assertLess(b.design(k, GOAL, Q(1, 20), limit - 1)[1], full[1])
        for delta in product((-2, 0, 1), repeat=4):
            max_linear = max(sum(v * x for v, x in zip(corner, delta, strict=True))
                             for corner in product((-3, 3), repeat=4))
            self.assertEqual(max_linear, 3 * sum(map(abs, delta)))

    def test_target_cover_and_hidden_signs(self):
        # Every set of up to s observed pairs is covered. Exercise nondivisible
        # bucket sizes, an odd singleton, and conditional sign complements.
        for pairs, s in ((20, 1), (41, 2)):
            buckets = 20 * s
            for observed in combinations(range(pairs), s):
                selection = {i % buckets for i in observed}
                selection.update(sorted(set(range(buckets)) - selection)[:s - len(selection)])
                mask = {i for i in range(pairs) if i % buckets in selection}
                self.assertTrue(mask.issuperset(observed))
                self.assertLessEqual(10 * len(mask), pairs)
            for extra in (0, 1):
                k = pairs * 2 + extra
                for eps in (Q(0), Q(1, 128)):
                    for size in (0, s, pairs // 10):
                        mask = set(range(size))

                        def weights(omitted, complement=False):
                            level = Q(2 * pairs, pairs - len(omitted))
                            v = []
                            for i in range(pairs):
                                pair = [0, 0] if i in omitted else [level, 0]
                                if (i % 2 == 1) ^ (complement and i not in mask):
                                    pair.reverse()
                                v.extend(eps + (1 - eps) * x for x in pair)
                            return tuple(v + [1] * extra)

                        source = weights(set())
                        target = weights(mask)
                        cost = [Q(31, 12) - 2 * x for x in target]
                        self.assertTrue(b.aligned(source, cost, target, ignore_small=bool(eps)))
                        distance = sum(abs(x - y) for x, y in zip(source, target, strict=True))
                        self.assertEqual(distance, 4 * (1 - eps) * size)
                        self.assertLessEqual(distance / k, Q(1, 5))
                        self.assertGreaterEqual(min(target), eps)
                        if eps:
                            self.assertFalse(b.aligned(source, cost, target))
                        for m in (1, (k + 1) // 2, k):
                            self.assertLessEqual(b.expected(source, m, cost), -Q(m, 42))
                            self.assertGreaterEqual(b.expected(source, m, target), Q(m, 2))
                        other = weights(mask, True)
                        for x, y in zip(target, other, strict=True):
                            self.assertLessEqual((x + y) / 2, Q(10, 9))
                        # A nonzero action costs more on at least one target.
                        q = [Q((i + size) % 3, 2) for i in range(k)]
                        self.assertGreater(max(b.outcomes(v, q)[0] for v in (target, other)), 0)

    def test_ceilings_separated_by_one_unit_in_the_100th_decimal(self):
        # Consecutive decimals straddling 3 * exp(-80000 / 31752).
        above = Q("0.241493181466315983291016107835838295381745052179794462"
                  "2100659703093087581176290138420770533095244071")
        self.assertEqual(b.design(2, Q(1, 8), above), (1, 80000))
        self.assertEqual(b.design(2, Q(1, 8), above - Q(1, 10 ** 100)), (1, 80001))

    def test_design_and_invalid_inputs(self):
        self.assertEqual(b.design(100, GOAL, Q(1, 20)), (30, 4334))
        self.assertGreater(b.design(100, GOAL, Q(1, 10 ** 400), 3)[1], 4334)
        for fn, args in (
            (b.family, ((1,),)), (b.family, ((3, 0, 0),)),
            (b.price, (-1,)), (b.outcomes, (A, [0, 0, 1, 2])),
            (b.rounded_null, ((-1, 0),)), (b.flags, ((1, 1), 1)),
            (b.flags, (A, 1, (2, 0, 0, Q(1, 240) + 2))),
            (b.flags, (A, GOAL, B)), (b.visits, ([1, 2, 1], 3, 2)),
            (b.visits, ([-1], 2, 1)), (b.design, (100, GOAL, 0)),
            (b.expected, (A, 5, A)), (b.aligned, (A, A, (4, 0, 0, 0))),
        ):
            with self.assertRaises(ValueError, msg=fn.__name__):
                fn(*args)


if __name__ == "__main__":
    unittest.main()
