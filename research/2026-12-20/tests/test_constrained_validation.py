"""Exact audit checks independent of the optimizer and the CDF accumulation."""
from fractions import Fraction as F
from itertools import product
from unittest import TestCase

from experiments.constrained_exact import Table, certify
from experiments.constrained_validation import audit


def atom(q, i, y, z):
    """Use the energy identity with centered point masses for the CRPS term."""
    law = tuple(zip(q.y, q.p[i], strict=True))
    left = sum(p*abs(y-v) for v, p in law)
    right = sum(p*abs(z-v) for v, p in law)
    within = sum(p*t*abs(v-u) for v, p in law for u, t in law)
    cross = (left+right-within-abs(y-z))/2
    wt = [(v, p*(4 if v >= 0 else 1)) for v, p in law]
    r = sum(p*abs(v) for v, p in wt)/sum(p for _, p in wt)
    return cross + (4 if y >= 0 else 1)*(4 if z >= 0 else 1)*(abs(y)-r)*(abs(z)-r)


def ordered(q, mu, sample):
    n = len(sample)
    value = F(0)
    for k, (i, y) in enumerate(sample):
        for j, (l, z) in enumerate(sample):
            if k != j and i == l:
                value += q.x[i]/mu[i]**2*atom(q, i, y, z)
    return value/(n*(n-1))


class Validation(TestCase):
    def setUp(self):
        self.q = Table(["1/4", "3/4", 0], ["-2/3", 0, 1],
                       [["1/2", "1/3", "1/6"], [0, "2/3", "1/3"], [0, 0, 1]])
        self.mu = (F(1,2), F(1,4), F(1,4))

    def test_off_grid_labels_zero_and_repeated_occurrences(self):
        sample = [(0, F(-1)), (0, F(0)), (0, F(0)), (0, F(3,5)),
                  (1, F(-1,3)), (1, F(-1,3)), (2, F(1)), (2, F(1))]
        compact = [(0, -1, 1), (0, 0, 2), (0, "3/5", 1), (1, "-1/3", 2), (2, 1, 2)]
        answer = audit(self.q, self.mu, compact)
        self.assertEqual(answer.size, 8)
        self.assertEqual(answer.ratio, 3)
        self.assertEqual(answer.sum_squared_ratios, F(37,4))
        self.assertEqual(answer.estimate, ordered(self.q, self.mu, sample))
        self.assertEqual(answer, audit(self.q, self.mu, [(i, y, 1) for i, y in reversed(sample)]))
        self.assertEqual(answer.upper, 6)

    def test_integrated_mean_and_variance_enumerating_all_samples(self):
        # Two outcomes per relevant input and one source-only input.
        q, mu = self.q, self.mu
        truth = [
            [(F(-1), F(3,4)), (F(0), F(1,4))],
            [(F(-1,3), F(1,5)), (F(1), F(4,5))],
            [(F(0), F(1))]]
        outcomes = [(i, y, mu[i]*p) for i, row in enumerate(truth) for y, p in row]
        want = sum(q.x[i]*p*r*atom(q, i, y, z)
                   for i, row in enumerate(truth) for y, p in row for z, r in row)
        h = [[q.x[i]/mu[i]**2*atom(q, i, y, z) if i == j else F(0)
              for j, z, _ in outcomes] for i, y, _ in outcomes]
        probs = [p for _, _, p in outcomes]
        second = sum(p*r*(h[i][j]-want)**2
                     for i, p in enumerate(probs) for j, r in enumerate(probs))
        first = sum(p*(sum(r*h[i][j] for j, r in enumerate(probs))-want)**2
                    for i, p in enumerate(probs))
        for n in (2, 3, 4):
            mean = variance = mass = F(0)
            for rows in product(outcomes, repeat=n):
                prob = F(1)
                for _, _, p in rows:
                    prob *= p
                a = audit(q, mu, [(i, y, 1) for i, y, _ in rows])
                mass += prob
                mean += prob*a.estimate
                variance += prob*(a.estimate-want)**2
            self.assertEqual(mass, 1)
            self.assertEqual(mean, want)
            self.assertEqual(variance, (2*second+4*(n-2)*first)/(n*(n-1)))
            self.assertLessEqual(variance, 72*3*want/n + 648*F(37,4)/(n*(n-1)))

    def test_inversion_upper_rounding_and_clipping(self):
        q = Table([1], [-1, 1], [["1/2", "1/2"]])
        for counts in [(6000, 6000), (3000, 9000)]:
            n = sum(counts)
            a = audit(q, [1], [(0, -1, counts[0]), (0, 1, counts[1])])
            self.assertEqual(a.estimate, F((counts[0]-counts[1])**2-n, 2*n*(n-1)))
            self.assertEqual(a.estimate < 0, counts[0] == counts[1])
            base = max(F(0), a.estimate)
            self.assertGreaterEqual(a.upper, base)
            self.assertLess(a.upper, 6)
            slack = (a.upper-base)**2-(72*a.upper/n+F(648, n*(n-1)))/a.alpha
            self.assertGreaterEqual(slack, 0)
            self.assertLess(slack, F(1, 10**20))

    def test_exact_decision_uses_deployment_budget_directly(self):
        q = Table(["1/8", "7/8"], [-1, 1], [[0, 1], [1, 0]])
        for n in (1000, 10000, 100000, 1000000):
            a = audit(q, q.x, [(0, 1, n//8), (1, -1, n-n//8)])
            self.assertEqual(a.estimate, 0)
            result = certify(q, [-1, 1], a.upper, upper="1/8")
            self.assertEqual(result.lower > 0, n >= 100000)
            self.assertTrue(result.issued == ((1, -1) if n >= 100000 else (-1, 1)))
            if n == 1000000:
                self.assertTrue(F("1.3891") < result.lower < F("1.3892"))

    def test_pair_prior_second_moment_under_shift(self):
        # Verify the lower-bound likelihood calculation with a finite product law.
        p, d, n, count, m = F(1,8), F(1,12), 3, 4, F(3,2)
        mu = [1/(count*m)]*count + [1-1/m]
        signs = list(product((-1, 1), repeat=count//2))
        def likelihoods(s):
            high = [p+s[j//2]*(-1)**j*d for j in range(count)] + [p]
            return [v*u for v, a in zip(mu, high, strict=True) for u in (a, 1-a)]
        null = likelihoods([0, 0])
        laws = [likelihoods(s) for s in signs]
        second = F(0)
        for i, j, k in product(range(len(null)), repeat=n):
            marginal = sum(law[i]*law[j]*law[k] for law in laws)/len(laws)
            second += marginal**2/(null[i]*null[j]*null[k])
        coef = 2*d*d/(count*m*p*(1-p))
        self.assertEqual(second, sum((1+coef*sum(s))**n for s in signs)/len(signs))
        self.assertGreater(second, 1)

    def test_support_and_validation_contract(self):
        obs = [(0, 0, 2)]
        for mu in ([1, 0, 0], [1], [0, 0, 0], [-1, 1, 1]):
            with self.assertRaises(ValueError):
                audit(self.q, mu, obs)
        for bad in ([], [(1, 0, 1)], [(0, 2, 2)], [(0, 1, True)], [(True, 0, 2)],
                    [(-1, 0, 2)], [(3, 0, 2)], [(1, 0, 0)], [(0, 0, -2)]):
            with self.assertRaises(ValueError):
                audit(self.q, self.mu, bad)
        with self.assertRaises(TypeError):
            audit(self.q, self.mu, [(0, .5, 2)])
        for alpha in (0, 1, -1):
            with self.assertRaises(ValueError):
                audit(self.q, self.mu, obs, alpha)
        with self.assertRaises(ValueError):
            audit(self.q, self.q.x, [(2, 0, 2)])
        self.assertEqual(audit(self.q, self.q.x, obs).sum_squared_ratios, 2)
