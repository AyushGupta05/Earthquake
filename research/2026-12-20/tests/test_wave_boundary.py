"""Independent finite checks of the critical matching comparison and policy."""
import itertools
import math
import unittest
from fractions import Fraction as Q

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr

from experiments import wave_blocks as bl
from experiments import wave_boundary as b


def probability(delta, x, y):
    # P(-1) = 2/3. Both one-variable marginals are unchanged.
    return 1+delta*x*y/2


def arrays(n, t):
    """All indexed lists for the same nonsymmetric two-point marginal."""
    vals = np.array([-1., 2.])
    weights = np.array([2/3, 1/3])
    kernel = probability(t, vals[:, None], vals[None, :])
    xi = np.array(list(itertools.product(range(2), repeat=2*n)))
    null = np.prod(weights[xi], axis=1)
    maps = list(itertools.permutations(range(n)))
    like = np.array([np.prod(kernel[xi[:, :n], xi[:, [n+i for i in pi]]], axis=1)
                     for pi in maps])
    return null, maps, like, kernel, weights


def independent(tau, know):
    """Direct scalar integration after removing the shift when the sign is known."""
    shift = 0. if know else .25

    def density(x):
        return (math.exp(-.5*(x-shift)**2)+math.exp(-.5*(x+shift)**2))/(2*math.sqrt(2*math.pi))

    def odds(x):
        return math.exp(tau)*density(x-2.5)/(99*density(x))

    cut = brentq(lambda z: odds(z)-1, 2, 4, xtol=1e-14)

    def absolute(x, high):
        forecast = (odds(x)-1)/20 if x < cut else 1.
        if high:
            return (abs(1.-forecast)+abs(1.1-forecast))/2
        if forecast >= 0:
            return forecast+.05
        return (forecast**2+(forecast+.1)**2)/.2

    r, t = [quad(lambda x: absolute(x, high)*density(x-2.5*high), -11, 14,
                 points=[cut], epsabs=1e-13, epsrel=1e-13)[0] for high in (False, True)]
    return np.array([.99*r+.01*t, t])


class Critical(unittest.TestCase):
    def test_cycle_exponents_characteristic_functions_and_affinities(self):
        for n in (2, 3, 4):
            null, maps, L, K, w = arrays(n, .2)
            np.testing.assert_allclose((L*null).sum(axis=1), 1., rtol=1e-13)
            # Test the unnormalized characteristic function, the affinity
            # and the ordinary cross moment by two separate computations.
            for a, d in ((1+.6j, 1-.13j), (.5, .5), (1., 1.)):
                left, right = (np.sqrt(w[:, None]*w[None, :])*K**power for power in (a, d))
                op = np.einsum("ij,kj->ik", left, right)
                traces = {}
                power = np.eye(2)
                for j in range(1, n+1):
                    power = np.einsum("ij,jk->ik", power, op)
                    traces[j] = np.trace(power)
                for i, pi in enumerate(maps):
                    got = np.sum(null*L[0]**a*L[i]**d)
                    expected = math.prod(traces[j]**c
                                         for j, c in bl.cycle_counts(pi).items())
                    self.assertAlmostEqual(abs(got-expected), 0., places=11)

    def test_high_overlap_affinity_and_discarded_mass(self):
        for n in (2, 3, 4):
            null, maps, L, _, _ = arrays(n, .15)
            cap = 1.07
            truncated = np.where(L <= cap, L, 0.)
            affinity = (np.sqrt(L*L[0])*null).sum(axis=1)
            actual = (truncated*truncated[0]*null).sum(axis=1)
            self.assertTrue((actual <= cap*affinity+1e-13).all())
            upper = [math.exp(-.15**2*(n-bl.cycle_counts(p)[1])/8) for p in maps]
            self.assertTrue((affinity <= np.array(upper)+1e-13).all())
            # Verify the simulation error bound with the same cut.
            common, discarded = truncated.mean(axis=0), (L-truncated).mean(axis=0)
            mass = np.sum(null*discarded)
            self.assertTrue(0 < mass < 1)
            for q in (0., .25, .5, 1.):
                sim = 1-q+q*discarded/mass
                target = L.mean(axis=0)
                err = np.sum(null*np.abs(target-sim))
                bound = np.sum(null*np.abs(common-(1-q)))+abs(mass-q)
                self.assertLessEqual(err, bound+1e-13)

    def test_wrong_sign_products_and_markov_bound(self):
        for n in (2, 3, 4):
            null, maps, L, _, _ = arrays(n, .2)
            opposite = arrays(n, -.2)[2]
            for i, pi in enumerate(maps):
                true = np.sum(null*L[0]*opposite[i])
                via_cycles = math.prod((1+(-.04)**j)**c
                                       for j, c in bl.cycle_counts(pi).items())
                self.assertAlmostEqual(true, via_cycles, places=12)
            pick = [i for i, p in enumerate(maps) if all(p[j] == (p[0]+j) % n for j in range(n))]
            actual = null*L[pick].mean(axis=0)
            for threshold in (1.1, 1.4, 1.9):
                false = np.sum(actual*(opposite[pick].max(axis=0) > threshold))
                self.assertLessEqual(false, sum(np.sum(actual*x) for x in opposite[pick])/threshold)

    def test_informative_wrong_sign_scan_bound(self):
        n = 3
        null, maps, L, _, _ = arrays(n, -.4)
        trials = arrays(n, .4)[2]
        support = [i for i, p in enumerate(maps) if all(p[j] == (p[0]+j) % n for j in range(n))]
        true = null*L[support].mean(axis=0)
        wrong = trials[support]
        chance = np.sum(true*(wrong.max(axis=0) > 4.))
        bound = np.sum(true*wrong.sum(axis=0))/4
        self.assertGreater(chance, 0.)
        self.assertLess(chance, bound)
        self.assertLess(bound, .65)
        self.assertAlmostEqual(chance, 1.09739e-5, places=9)

    def test_distribution_of_a_blank(self):
        for q, r in itertools.product((0., .1, .33, 1.), repeat=2):
            p = np.array((q, 0., 1.-q))
            m = np.array((0., r, 1.-r))
            self.assertAlmostEqual(.5*sum(abs(p-m)), max(q, r))
            self.assertAlmostEqual(.5*np.minimum(p, m).sum(), (1-max(q, r))/2)

    def test_decision_inequalities_and_table(self):
        reference = independent(0., False)*[1., .95]
        base = independent(float(b.TILT), False)
        given = independent(float(b.TILT), True)
        for w in (-1, 0, 1):
            calculated = b.conditional(w)
            for v, truth in zip(calculated, given if w else base, strict=True):
                self.assertLessEqual(float(v.left())-1e-13, truth)
                self.assertGreaterEqual(float(v.right())+1e-13, truth)
        result = {k: (lo, hi) for k, lo, hi in b.bounds()}
        low = (1.-float(b.LOW))*base+float(b.LOW)*given-reference
        high = reference-((1.-float(b.HIGH))*base+float(b.HIGH)*given)
        self.assertGreater(low[0]+.01*math.expm1(float(b.TILT))*low[1],
                           float(result["lower_dual_excess"][0]))
        self.assertGreater(high[0], float(result["upper_overall_slack"][0]))
        self.assertGreater(high[1], float(result["upper_high_slack"][0]))
        self.assertLess(ndtr(-.827), float(b.LOW))
        self.assertGreater(ndtr(-.824), float(b.HIGH))
        self.assertLess(float(b.LOW), float(b.HIGH))
        self.assertEqual(b.RESULT.read_bytes(), b.certificate().encode("ascii"))
        with self.assertRaises(ValueError):
            b.conditional(Q(1, 2))


if __name__ == "__main__":
    unittest.main()
