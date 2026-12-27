"""Deterministic checks of the proof mechanisms. No new benchmark trials."""

from fractions import Fraction as Q
import itertools as it
import math
import unittest

import numpy as np


def reference(m, p, q, strength):
    xy = np.array(list(it.product((0, 1), repeat=2*m)))
    prob = np.array([p]*m+[q]*m)
    mass = np.prod(np.where(xy, prob, 1-prob), axis=1)
    x, y = xy[:, :m]-p, xy[:, m:]-q
    likelihood = 1 + strength*x[:, :, None]*y[:, None, :]
    r = strength**2 * p*(1-p)*q*(1-q)
    return likelihood, mass, r


def law(K, right):
    return np.prod(K[:, range(len(right)), right], axis=1)


def tv(a, b, mass):
    return np.sum(mass*np.abs(a-b))/2


def swap(positions, destinations):
    out = np.arange(len(positions)+len(destinations))
    out[:len(positions)] = positions
    k = len(positions)
    for j, i in enumerate(destinations):
        out[k+j], out[i] = out[i], out[k+j]
    return out


def gain(k, n, eta):
    if k == 0:
        return 0.
    return ((1+1j*eta/math.sqrt(k))**min(n, k)).imag


class StructureTests(unittest.TestCase):
    def test_unpaired_conversion(self):
        # Independently enumerate every injection used to remove correlations.
        for k in range(1, 5):
            for u in range(1, min(k, 6-k)+1):
                n = k+u
                K, mass, r = reference(n, 1/3, .61, .8)
                target = law(K, np.arange(k))
                shuffled = np.mean([law(K, swap(range(k), dest))
                                    for dest in it.permutations(range(k), u)], axis=0)
                self.assertAlmostEqual(np.sum(shuffled*mass), 1)
                # The actual centered-factor L2 bound, before simplification.
                scale = 2*r+r*r
                bound2 = 4*(u/k)**2*sum(math.comb(k, j)*j*j*scale**j for j in range(1, k+1))
                self.assertLessEqual(np.sum((target-shuffled)**2*mass), bound2+1e-13)

    def test_two_ambiguous_rows(self):
        # The guesses agree on the two ambiguous rows with probability 1/2.
        # Given agreement the guess is wrong with probability 1/2.
        # The N=m-2 arm is exact for the paired-only output.
        for m in range(3, 9):
            delta = .1/math.sqrt(m)
            K, mass, r = reference(m, .5, .5, 4*delta)
            ref = law(K, np.arange(m))
            total = np.zeros_like(ref)
            for a, b in it.combinations(range(m), 2):
                order = np.arange(m)
                order[a], order[b] = b, a
                total += law(K, order)
            ordered = .25*tv(ref, law(K, order), mass)
            hidden = .25*tv(ref, total/math.comb(m, 2), mass)
            self.assertAlmostEqual(ordered, delta/8)
            self.assertLess(hidden, ordered)
            self.assertLessEqual(hidden, .5*math.exp(m*r/2)*math.sqrt((1+m*r)*r/m))

    def test_uniform_envelopes(self):
        # Both rewards have identical optimal value on every ideal count.
        for m in (1, 4, 21, 128):
            eta = .1/math.sqrt(m)
            for n, k in it.product(range(m+1), repeat=2):
                f_n = gain(n, n, eta)
                f_k = gain(k, k, eta)
                g = gain(k, n, eta)
                self.assertLessEqual(2*g-f_k, f_n+1e-13)
                self.assertGreaterEqual(f_k-g+1e-13, .95*eta*max(0, math.sqrt(k)-math.sqrt(n)))
                extra = math.sqrt(max(0, n-k))
                if k > 0:
                    extra = min(extra, max(0, n-k)/math.sqrt(k))
                self.assertLessEqual(g+1.05*eta*.2*extra, f_n+1e-13)

    def test_transport_menu(self):
        m = 6
        eta = .1/math.sqrt(m)
        counts = list(it.product(range(m+1), repeat=2))
        def price(k):
            a, b = map(math.sqrt, k)
            return .9*eta*max(0., a-.75, b-.8, .6*(a+b)-.2)
        for n in counts:
            val = max(price(k)+sum(gain(i, j, eta)-gain(i, i, eta)
                                   for i, j in zip(k, n)) for k in counts)
            self.assertAlmostEqual(val, price(n))

    def test_finite_collision_obstruction(self):
        # For any fixed finite d at least three rows permit amplifying
        # the sign on the first label pair when the first three labels repeat.
        for d, eta in it.product((1, 3, 100), (Q(1, 10), Q(1, 3))):
            repeat = Q(1, d**4)
            a = repeat*(1-eta**2)/2
            missing = a/(1+a)
            self.assertGreater(missing, 0)
            for bias in (0, eta, -eta):
                maj = sum((1 if sum(signs)>0 else -1)
                          * math.prod((1+s*bias)*Q(1, 2) for s in signs)
                          for signs in it.product((-1, 1), repeat=3))
                full = (1-repeat)*bias + repeat*maj
                self.assertEqual((1-missing)*full, bias)

    def test_moment_design(self):
        # Positive/negative barycentric weights induce matching laws on any
        # fixed r activation indicators. Exact fractions, no simulation.
        for r in range(1, 9):
            for multiple in (10, 70, 1000):
                nodes = [0, 1]+[multiple*j for j in range(1, r+1)]
                signed = [Q(1, math.prod(x-y for y in nodes if y != x)) for x in nodes]
                for j in range(r+1):
                    self.assertEqual(sum(c*x**j for x, c in zip(nodes, signed)), 0)
                self.assertLess(signed[0]*signed[1], 0)
                for j in range(r+1):
                    # Probability of any specified pattern of j active groups.
                    B = r*multiple
                    difference = sum(c*math.comb(x, j)*math.comb(B-x, r-j)
                                     for x, c in zip(nodes, signed))
                    self.assertEqual(difference, 0)

    def test_binary_gain_constants(self):
        self.assertGreater(Q(5, 2)*Q(5, 6)**5, 1)
        pivot = Q(127*math.comb(126, 63), 2**126)*Q(1023, 1024)**63/2
        self.assertGreater(pivot, Q(48, 13))


if __name__ == "__main__":
    unittest.main()
