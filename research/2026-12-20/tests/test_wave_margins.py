"""Independent small-instance checks for smooth fixed-marginal separation."""
import unittest
from fractions import Fraction as Q
from math import comb

from experiments import wave_margins as m


def moment(n, k, power, upto=Q(1)):
    # Integrate the polynomial term by term. No beta-function identities.
    return sum(n*comb(n-1, k)*comb(n-1-k, j)*(-1)**j*upto**(k+j+power+1)/(k+j+power+1)
               for j in range(n-k))


class Margins(unittest.TestCase):
    def test_small_cells(self):
        for n in range(2, 14):
            for k in range(n):
                self.assertEqual(moment(n, k, 0), 1)
                r1, r2 = moment(n, k, 1), moment(n, k, 2)
                self.assertEqual(r1, Q(k+1, n+1))
                for u in [Q(k, n), Q(k+1, n)]:
                    self.assertLessEqual(r2-2*u*r1+u*u, Q(1, n))
            for v in [Q(0), Q(2, 9), Q(3, 4), Q(1)]:
                values = [m.bernstein_density(n, k, v) for k in range(n)]
                self.assertEqual(sum(values), n)
                for k, y in enumerate(values):
                    self.assertEqual(y, m.bernstein_density(n, n-1-k, 1-v))

    def test_marginal(self):
        # Density is a fixed mixture of two small kernels.
        def g(i, t):
            return (moment(1, 0, i, t)+224*moment(7, 0, i, t))/225
        p, d, slope = m.target()
        self.assertEqual(1-g(0, Q(1, 2)), p)
        low = g(1, Q(1, 2))
        high = g(1, Q(1))-low
        self.assertEqual(d, high/p-low/(1-p))
        self.assertEqual(d, Q(191, 396))
        self.assertEqual(slope, 225)

    def test_exchange_and_rank_embedding(self):
        # Exact discrete-rank version. Integrate out the rank after clipping.
        for a, b in ((m.REVEAL, m.NOISY), (m.NOISY, m.REVEAL)):
            task, _ = m.check(a, b, m.distance(a, b)[1])
            for s in (-1, 1):
                for truth in (0, 1):
                    agg = risk = denom = Q(0)
                    for j in range(1, 7):
                        u = Q(j, 7)
                        lo, hi = u*u/2, (1+u)/2
                        pred = Q((5*j+3) % 7, 6)
                        y = hi if truth else lo
                        risk += abs(y-(lo+pred*(hi-lo)))
                        agg += pred*(hi-lo)
                        denom += hi-lo
                    self.assertEqual(risk/denom, abs(truth-agg/denom))
                for (x, mass, rate), (xr, mr, rr) in zip(
                        sorted(task.law(s), key=lambda v: str(v[0])),
                        sorted(task.law(-s), key=lambda v: str(-v[0] if isinstance(v[0], int) else v[0]))):
                    self.assertEqual((x, mass, rate), (-xr if isinstance(xr, int) else xr, mr, rr))

    def test_certificates(self):
        p, d, _ = m.target()
        for a, b, t, diff in ((m.REVEAL, m.NOISY, Q(0), Q(3, 20)),
                              (m.NOISY, m.REVEAL, Q(1, 2), Q(1, 20))):
            s = m.certify(a, b)
            self.assertEqual((s.cut, s.gap), (t, diff))
            self.assertEqual(s.success_slack+s.perturb, d*p*diff/80)
            self.assertEqual(s.violation+s.perturb, d*p*diff/40)
            self.assertLess(0, s.perturb)
            self.assertLess(s.perturb, s.success_slack)
            self.assertLess(0, s.violation)
            self.assertIn(s.cells, {10**60, 10**64})
            with self.assertRaises(ValueError):
                m.certify(a, a)

    def test_small_copula(self):
        # Generate a singular uniform-rank pair by cyclically shifting cells.
        # Check exact marginals, mirror symmetry and strict positivity after smoothing.
        for n in range(2, 9):
            def density(s, x, v):
                val = Q(0)
                for k in range(n):
                    j = k if s == 1 else n-1-k
                    val += m.bernstein_density(n, j, x)*m.bernstein_density(n, (k+1) % n, v)/n
                return (1-Q(1, n))*val+Q(1, n)
            for x in [Q(0), Q(1, 4), Q(1)]:
                for v in [Q(0), Q(1, 3), Q(1)]:
                    self.assertGreater(density(1, x, v), 0)
                    self.assertEqual(density(1, x, v), density(-1, 1-x, v))
                for s in (1, -1):
                    a = sum(m.bernstein_density(n, k if s == 1 else n-1-k, x)
                            *moment(n, (k+1) % n, 0) for k in range(n))
                    b = sum(moment(n, k if s == 1 else n-1-k, 0)
                            *m.bernstein_density(n, (k+1) % n, x) for k in range(n))
                    self.assertEqual((a, b), (n, n))
