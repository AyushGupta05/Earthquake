"""Independent checks of the finite observation comparison and rank calculation."""
from collections import Counter
import csv
from fractions import Fraction as Q
from itertools import product
import math
import unittest

import numpy as np
from scipy.special import ndtr

from experiments import wave_centering as wc

if __package__:
    from .test_wave_gaussian import direct
else:
    from test_wave_gaussian import direct


def polynomial():
    # Form the projector directly from its basis, without computing pair counts.
    basis = np.zeros((5, 8))
    for i in range(4):
        basis[i, 2*i:2*i+2] = np.array([-1., 1.])/math.sqrt(2.)
    basis[-1] = 1/math.sqrt(8.)
    proj = np.einsum('ai,aj->ij', basis, basis)
    zz = np.array(list(product([-1., 1.], repeat=8)))
    lens = np.einsum('bi,ij,bj->b', zz, proj, zz)
    counts = Counter(round(2*x) for x in lens)
    poly = np.array([counts[k] for k in range(17)], dtype=object)
    out = np.array([1], dtype=object)
    for _ in range(8):
        out = np.convolve(out, poly)
    return {i: z for i, z in enumerate(out) if z}


def group_masses():
    # Integrate the two signed probabilities separately, using both tails
    # in survival-function form to avoid subtraction near one.
    mass = np.zeros((101, 2))
    grid = np.r_[np.arange(65)/16, math.inf]
    for i, count in polynomial().items():
        s = float(wc.strength(i))
        pr = count/2**64
        if not s:
            mass[0, :] += pr/2
            continue
        positive, negative = (-np.diff(ndtr(d*s-grid)) for d in (1, -1))
        w = (positive-negative)/(positive+negative)
        idx = np.rint(100*np.round(w, 12)).astype(int)
        for j, prob in enumerate((positive, negative)):
            np.add.at(mass[:, j], idx, pr*prob)
    return mass


def table():
    with wc.RESULT.open(encoding="ascii", newline="") as src:
        return {o["quantity"]: tuple(Q(o[k]) if o[k] else None for k in ("lower", "upper"))
                for o in csv.DictReader(src)}


class Centering(unittest.TestCase):
    def test_lengths(self):
        self.assertEqual(wc.energies(), polynomial())
        self.assertEqual(sum(wc.energies().values()), 2**64)
        self.assertEqual(wc.one_key(), {0: 6, 4: 8, 5: 48, 8: 48, 12: 48, 13: 80, 16: 18})
        for i in range(129):
            s = wc.strength(i)
            self.assertLessEqual(s*s, Q(i, 256))
            self.assertGreater((s+Q(1, 10**9))**2, Q(i, 256))
        for i in (-1, 129, 1., True):
            with self.assertRaises(ValueError):
                wc.strength(i)

    def test_projection_without_alignment(self):
        # A fixed rank need not give a constant squared length.
        v = np.array(list(product([-1., 1.], repeat=8)))
        raw = np.random.default_rng(261227).normal(size=(8, 8))
        q, _ = np.linalg.qr(raw)
        for rank in range(1, 9):
            a = np.einsum('ij,kj->ik', q[:, :rank], q[:, :rank])
            length = np.einsum('bi,ij,bj->b', v, a, v)
            self.assertAlmostEqual(length.mean(), rank, places=12)
            self.assertAlmostEqual(length.var(), 2*(rank-np.square(a.diagonal()).sum()), places=12)
        # One direction chosen *after* seeing the signs recovers all energy.
        self.assertTrue(np.allclose(np.einsum('bi,bi->b', v, v/math.sqrt(8.))**2, 8))

    def test_obstructions(self):
        _, _, a, d = wc.lower_bounds()
        self.assertEqual(d, Q(325, 10**9))
        self.assertGreater(a, d)
        # Optimal ratio occurs at x+y=sqrt(2) and min(x,y)=0.
        factor = .5*(1+math.sqrt(2.))
        self.assertLess(factor, 1.21)
        for k in [1, 2, 8, 10000]:
            x = 1/(16*k)
            chi = math.expm1(k*(-2*math.log1p(-x)-math.log1p(-x*x)))
            self.assertGreater((59.8-305*factor*chi)/10**6, float(a))
        self.assertLessEqual(table()["anonymous_weighted_gap"][0], a)
        self.assertEqual(table()["contrasts_weighted_gap"][0], d)

    def test_finite_policy_at_each_sign(self):
        m = group_masses()
        self.assertAlmostEqual(m.sum(), 1, places=13)
        populated = np.flatnonzero(m.sum(axis=1))
        self.assertEqual(len(populated), table()["posterior_groups"][0])
        baseline = sum((np.array(direct(0., z/4, 0.))/2 for z in (-1, 1)))
        goal = baseline*np.array([1., .95])
        for sign in [-1, 1]:
            vals = np.zeros(2)
            for i in populated:
                q = round((m[i, 0]-m[i, 1])/m[i].sum(), 12)
                for j in range(2):
                    direction = sign*(1-2*j)
                    for z in (-1, 1):
                        r = direct(q*z*direction, .25*z*sign)
                        vals += np.array(r)*m[i, j]/2
            for k, name in enumerate(("overall", "high")):
                cert = table()
                self.assertLess(vals[k], float(cert["combined_"+name][1]))
                self.assertGreater(goal[k]-vals[k], float(cert["combined_"+name+"_slack"][0]))
                self.assertAlmostEqual(vals[k], float(cert["combined_"+name][1]), delta=1.e-6)
                self.assertLess(cert["combined_"+name][1], cert[name+"_limit"][0])


if __name__ == "__main__":
    unittest.main()
