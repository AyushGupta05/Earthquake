"""Check decision code by numerical quadrature and independent convex programs."""

import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog

from risk import (GAIN, TAIL, WIDTH, Frontier, Problem, differences, losses,
                  median, shifted, tilted, top)


def integrals(f):
    def cell(left):
        return quad(lambda y: abs(y - f), left, left + WIDTH,
                    points=[f], epsabs=1e-13)[0] / WIDTH
    return np.array([cell(0), cell(1 - WIDTH)])


class TestRisk(unittest.TestCase):
    def test_integrals(self):
        for f in np.linspace(0, 1, 71):
            val = integrals(f)
            np.testing.assert_allclose(losses(f), val, atol=1e-13)
            np.testing.assert_allclose(differences(f, 0.072), val - integrals(0.072), atol=1e-13)
        for q in (0.01, 0.2, 0.5, 0.999):
            for k, h in ((1, 0), (1, 2), (0, 1), (1, 300)):
                w = np.array([k * (1 - q), (k + h) * q])
                f = tilted(q, k, h)
                grid = np.linspace(0, 1, 10001)
                bound = np.sum(w[:, None] * np.array(losses(grid)), axis=0).min()
                self.assertLessEqual(np.sum(w * integrals(f)), bound + 1e-12)

    def test_bands(self):
        z = np.array([0.1, 0.3, 0.3, 0.6, 0.7])
        for d in (-0.9, -0.07, 0.0, 0.212, 0.94):
            x, mass = shifted(z, d)
            for t in np.linspace(0, 1, 201, endpoint=False):
                self.assertAlmostEqual(mass[x <= t].sum(), np.clip((z <= t).mean() - d, 0, 1))
            self.assertAlmostEqual(mass.sum(), 1.0)
        self.assertAlmostEqual(top(z, 0.15), (0.7 + 0.3) / 1.5)
        self.assertAlmostEqual(top(z, 1.0), 0.0)

    def test_independent_linear_program(self):
        support, mass = np.array([0., .27, .68, .81]), np.array([.25, .5, .2, .05])
        for D, a in ((.018, .7), (.0025, .24), (.009, .48)):
            p = Problem(D, a, .043)
            front = Frontier(p, support, mass)
            lo, hi, t, _ = front.solve()
            self.assertLessEqual(hi - lo, 2.1e-11)
            for u in np.linspace(0, 1, 51):
                self.assertLessEqual(front.value(u), hi + 1e-10)
            # Primal LP over action mixtures. Include a uniform action grid and
            # exact weighted quantiles on each side of the reported dual point.
            states = [(1 - D, p.outside)]
            for z, w in zip(support, mass):
                states.extend((D * w / 2, (1 + p.eps * (s * z - a)) / 2) for s in (-1, 1))
            actions = list(np.linspace(0, 1, 61))
            for _, q in states:
                for u in (max(0, t - 1e-6), t, min(1, t + 1e-6)):
                    l = (1 - u) / (D * p.eps)
                    b = (l + u / TAIL) * q
                    c = l * (1 - q)
                    actions.append(WIDTH * (b + c) / (2 * c) if c >= b else 1 - WIDTH * (b + c) / (2 * b))
            ls = np.array([integrals(f) for f in actions])
            ref = np.array([integrals(median(p.inside)), integrals(median(p.outside))])
            a0, a1 = [], []
            for i, (w, q) in enumerate(states):
                delta = ls - ref[int(i == 0)]
                a0.extend(w * ((1 - q) * delta[:, 0] + q * delta[:, 1]) / (D * p.eps))
                a1.extend(w * q * delta[:, 1] / TAIL)
            n = len(states)
            eq = np.column_stack((np.kron(np.eye(n), np.ones(len(actions))), np.zeros(n)))
            lp = linprog(
                np.r_[np.zeros(len(a0)), 1.0],
                A_ub=[a0 + [-1.0], a1 + [-1.0]], b_ub=[0, -GAIN * p.baselines()[1]],
                A_eq=eq, b_eq=np.ones(n), bounds=[(0, 1)] * len(a0) + [(None, None)],
                method="highs", options={"primal_feasibility_tolerance": 1e-9,
                                         "dual_feasibility_tolerance": 1e-9},
            )
            self.assertTrue(lp.success)
            self.assertTrue(math.isclose(lp.fun, hi, abs_tol=5e-8))

    def test_monotonicity(self):
        p = Problem(.018, .7, .022)
        z = np.linspace(.01, .98, 50)
        frontiers = [Frontier(p, *shifted(z, d)) for d in [-.07, 0, .07]]
        for t in np.linspace(0, 1, 71):
            self.assertTrue(np.all(np.diff([f.value(t) for f in frontiers]) <= 1e-11))


if __name__ == "__main__":
    unittest.main()
