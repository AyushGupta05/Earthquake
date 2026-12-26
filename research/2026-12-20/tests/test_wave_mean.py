"""Independent checks for the sign example with a mean-risk target."""
import itertools
import math
import unittest
from collections import Counter
from fractions import Fraction as Q

import mpmath as mp
from scipy.integrate import quad
from scipy.optimize import brentq

from experiments import wave_mean_counts as ec, wave_mean_math as im
from experiments import wave_mean_risk as er, wave_mean as mc


def table(obs):
    left, right = obs
    a = sum(1 for x, _ in left if x < 0)
    b = sum(1 for y, _ in right if y < 0)
    cells = list(itertools.product((-1, 1), repeat=2))
    return (a, b), tuple([left.count(c) for c in cells] +
                         [right.count((y, x)) for x, y in cells])


def enumerate_obs(n):
    """Uncompressed observation probabilities via explicit hidden permutations."""
    signs = list(itertools.product((-1, 1), repeat=n))
    binary = list(itertools.product((0, 1), repeat=n))
    pos, neg = Counter(), Counter()
    for x, y in itertools.product(signs, repeat=2):
        for perm in itertools.permutations(range(n)):
            inv = [perm.index(j) for j in range(n)]
            for l, r in itertools.product(binary, repeat=2):
                for t, out in ((1, pos), (-1, neg)):
                    u = tuple((x[i], l[i]*t*y[perm[i]]) for i in range(n))
                    v = tuple((y[i], r[i]*t*x[inv[i]]) for i in range(n))
                    out[u, v] += 1
    return pos, neg


def same_mass(n):
    """Compute posterior moments from indexed strings, including erasures."""
    pos, neg = enumerate_obs(n)
    masses = Counter()
    for u, v in pos.keys() | neg.keys():
        a, b = pos[u, v], neg[u, v]
        erased = sum(z == 0 for _, z in u+v)
        mass = Q((a+b)*15**erased, 2*4**n*math.factorial(n)*16**(2*n))
        masses[Q(a-b, a+b)] += mass
    return masses


def precise(x):
    return mp.mpf(x.numerator)/x.denominator


class Erasures(unittest.TestCase):
    def test_sums_and_sufficiency(self):
        for n in (1, 2, 3):
            pos, neg = enumerate_obs(n)
            ref = dict(ec.counts(n, 2*n))
            total = Counter()
            for obs in pos.keys() | neg.keys():
                margins, cells = table(obs)
                total[margins, cells] += pos[obs]
                up = ref[margins][cells]
                down = ref[margins][ec.opposite(cells)]
                # Every observed ordering, even a zero under one sign.
                self.assertGreater(up+down, 0)
                self.assertEqual(up*neg[obs], down*pos[obs])
            self.assertEqual(+total, Counter({(ij, k): c*math.factorial(n)
                                               for ij, vals in ref.items()
                                               for k, c in vals.items()}))

    def test_moments_and_combination(self):
        for n in (1, 2, 3):
            masses = same_mass(n)
            self.assertEqual(sum(masses.values()), 1)
            stats = ec.moments(n, 2*n)
            self.assertEqual(stats["retained"], 1)
            for j in range(2):
                truth = sum(w*(1-x*x)*x**(2*j) for x, w in masses.items())
                self.assertLessEqual(stats[f"m{j}_lo"], truth)
                self.assertGreaterEqual(stats[f"m{j}_hi"], truth)
            # Posterior loss from directly multiplying likelihoods at prior 3/4.
            variance = Q(0)
            for (x, wx), (y, wy) in itertools.product(masses.items(), repeat=2):
                v = 3*(1+x)*(1+y)/4
                w = (1-x)*(1-y)/4
                if v+w > 0:
                    variance += wx*wy*4*v*w/(v+w)
            self.assertLessEqual(ec.variance_floor(stats), variance*Q(4, 3))
            truncated = ec.moments(n, 1)
            self.assertLess(ec.variance_floor(truncated), variance*Q(4, 3))

    def test_bounds_and_integer_counts(self):
        stats = ec.moments()
        self.assertEqual(stats["states"], 463963)
        self.assertEqual(stats["common"], 377375)
        self.assertGreater(ec.variance_floor(stats), Q(8118, 10000))
        for n, k in ((0, 0), (1, 3), (17, 1), (16, 7)):
            with self.assertRaises(ValueError):
                list(ec.counts(n, k))

    def test_one_channel(self):
        # Atomic joint laws of the latent sign theta and an input bit V.
        for v in ((1, 3, 5, 2), (0, 1, 0, 2), (1, 0, 0, 8)):
            data = list(zip(itertools.product((-1, 1), repeat=2), v))
            prior = Q(sum(t*a for (t, _), a in data), sum(v))
            m = Q(sum(z*a for (_, z), a in data), sum(v))
            c = Q(sum(t*z*a for (t, z), a in data), sum(v))-prior*m
            for s in (Q(0), Q(1, 2), Q(9, 10), Q(1)):
                actual = Q(0)
                for outcome in (-1, 1):
                    weights = [(t, (1+outcome*s*z)*a/(2*sum(v))) for (t, z), a in data]
                    den = sum(w for _, w in weights)
                    if den:
                        mean = sum(t*w for t, w in weights)/den
                        actual += den*(mean-prior)**2
                if abs(m) < 1:
                    self.assertEqual(actual, (c*s)**2/(1-(m*s)**2))
                    self.assertLessEqual(actual, (c*s)**2/(1-m*m))
                else:
                    self.assertEqual(actual, 0)


class Intervals(unittest.TestCase):
    def covered(self, band, x):
        self.assertLessEqual(precise(band.left()), x)
        self.assertGreaterEqual(precise(band.right()), x)

    def test_recurrences_and_special_functions(self):
        with mp.workdps(140):
            self.covered(im.C, 1/mp.sqrt(2*mp.pi))
            for t in (-110, -94, -11, -1, 0, Q(1, 5), 1, 11, 110):
                self.covered(im.exp_at(t), mp.exp(precise(t)))
            for t in (-5, -3, -1, 0, Q(1, 3), 2, 5):
                self.covered(im.cdf(t), mp.ncdf(precise(t)))
            for t in (0, 1, 2, 64, Q(1, 3)):
                self.covered(im.root(t), mp.sqrt(precise(t)))
            for mu in (er.B, -er.B, er.A+er.B, er.A-er.B):
                seen = list(im.normal_grid(mu, -11, Q(13, 4), 8192))
                for j in (0, 1, 371, 4008, 7188, 8191):
                    t = -11+Q(57, 4)*Q(2*j+1, 2*8192)
                    self.covered(im.Bounds(*seen[j]), mp.npdf(precise(t-mu)))
            for t in (Q(-119, 16), Q(4, 7)):
                u = im.enclose(t)
                v = im.enclose(Q(7, 9))
                self.covered(u/v, precise(t)*9/7)
                self.covered(u-v, precise(t)-mp.mpf(7)/9)
                self.covered(-v*u, -precise(t)*7/9)
            with self.assertRaises(ArithmeticError):
                im.enclose(0).reciprocal()
            with self.assertRaises(ValueError):
                im.cdf(6)
            with self.assertRaises(ValueError):
                im.exp_at(-111)
            with self.assertRaises(TypeError):
                im.enclose(0.1)

    def test_conditional_losses_by_quadrature(self):
        # Integrate both population losses directly using a floating-point
        # action, independent of the closed-form conditional risk identities.
        phi = lambda z: math.exp(-z*z/2)/math.sqrt(2*math.pi)
        for s, ref in ((0, True), (0, False), (Q(3, 4), False),
                       (Q(-4, 5), False), (1, False), (-1, False)):
            weight = (1+float(s))/2
            density = lambda z: weight*phi(z-.25)+(1-weight)*phi(z+.25)
            beta = (1 if ref else math.exp(.2))/99
            odds = lambda x: beta*density(x-2.5)/density(x)
            location = brentq(lambda x: odds(x)-1, 2, 4)
            def loss(x, high):
                m = 1. if x >= location else (odds(x)-1)/20
                if high:
                    return density(x-2.5)*(abs(1-m)+abs(1.1-m))/2
                cost = (m+.05) if m > 0 else 5*((m+.1)**2+m*m)
                return density(x)*cost
            overall, rare = er.conditional(s, ref)
            c, t = [quad(lambda x: loss(x, h), -14, 17, epsabs=1e-13,
                         epsrel=1e-13, points=[location])[0] for h in (False, True)]
            self.covered(overall, .99*c+.01*t)
            self.covered(rare, t)

    def test_paired_and_gaussian_limit(self):
        with mp.workdps(130):
            p = sum(mp.binomial(32, k)*mp.ncdf(-mp.sqrt(2*k)/4)
                    for k in range(33))/2**32
            err, r, t = er.paired()
            self.covered(err, p)
            self.assertLess(r.right(), Q(34, 1000))
            self.assertLess(t.right(), Q(77, 100))
        # Direct integration under a difference of independent Gamma(2,1)
        # variables at r=1/4, retaining a strictly larger integral.
        f = lambda x: x*math.exp(-x)
        h = lambda u: 1 - 3*math.tanh(u)**2/(4-math.tanh(u)**2)
        integral = quad(lambda u: f(u)*quad(lambda v: f(v)*h(u/3-v/5),
                                             0, 28, epsabs=1e-10)[0],
                        0, 28, epsabs=1e-10)[0]
        lower = float(er.limiting_floor())
        self.assertLess(lower, integral)
        self.assertGreater(lower, integral-.003)

    def test_display_rounding(self):
        for x in (Q(2, 7), Q(0), Q(-1, 9), Q(130), Q(-1, 10**18)):
            self.assertLessEqual(Q(mc.outward(x)), x)
            self.assertGreaterEqual(Q(mc.outward(x, True)), x)
