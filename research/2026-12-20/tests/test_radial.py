import unittest

import numpy as np

from experiments.radial import Population
from experiments.radial_checks import check, synthetic


class TestRadial(unittest.TestCase):
    def test_optional_boundary(self):
        # Optional high excess s-1 and equally weighted required excess -1.
        def risk(r, hard=False):
            op = Population([0., -1., 1.], [3., 0., 0.], [1, 2, 2], [0, 0, 0],
                            [2., 1., 1.], 0., r, hard=hard)
            return op.worst([1., 0., 0.], "high")
        self.assertAlmostEqual(risk(0.).value, -1.)
        self.assertAlmostEqual(risk(1.).value, 1.-np.sqrt(3.))
        self.assertAlmostEqual(risk(1., True).value, -.5)
        self.assertNotAlmostEqual(risk(1.).value, -.75)

    def test_reversal(self):
        # With a positive mass of optional inclusions, averaging individual
        # worst ratios gives a negative answer but the worst ratio is positive.
        op = Population([0., -1., 1., -1.], [3., 0., 0., 0.], [0, 1, 1, 1],
                        [1, 1, 1, 1], [4., 1., 1., 2.], 0., 1., gamma=1.)
        q = op.worst([.13, 0., 0., -1.75], "high").value
        self.assertLess((-.13+.125)/2., 0.)
        self.assertGreater(q, 0.)
        self.assertAlmostEqual(-.13-q+(.75-2*q)**2/4., 0.)

    def test_threshold_direction(self):
        # An event first able to enter at r=1 has zero possible radial mass,
        # but can enter at equality for the hard interval.
        for hard in [False, True]:
            op = Population([2., 1., -2.], [2., -1., -2.], [0, 1, 2], [1, 2, 2],
                            [1., 1., 1.], 0., 1., hard=hard)
            self.assertAlmostEqual(op.worst([2., 1., -2.], "high").possible,
                                   (1.+int(hard))/3.)
            self.assertAlmostEqual(op.worst([2., 1., -2.], "low").forced, (2.-int(hard))/3.)

    def test_nonnegative_mass(self):
        op = Population([2.], [0.], [3], [7], [1.], 0., 1.)
        for kind in ("low", "high"):
            self.assertIsNone(op.worst([1.], kind))
        self.assertAlmostEqual(op.worst([1.], "all").value, -1.)

    def test_sequence_change(self):
        def value(gamma, seq):
            op = Population([1., 1.], [3., 3.], [0, 1], seq, [1., 1.], 1., .5, gamma=gamma)
            return op.worst([2., 0.], "high").value
        self.assertAlmostEqual(value(1., [0, 1]), 0.)
        self.assertAlmostEqual(value(2., [0, 1]), 1./3.)
        self.assertAlmostEqual(value(2., [1, 1]), 0.)

    def test_atom_subgradient(self):
        # A maximizing constant label at a knot yields a valid supporting
        # plane including when the new report exactly equals that knot.
        op = Population([2., 3., 3.], [2.5]*3, [1]*3, [1]*3, [1., 1., 2.], 1., 1.)
        a = np.array([3., 2., 2.])
        z = op.worst(a, "all")
        rng = np.random.default_rng(983)
        for _ in range(50):
            b = a+rng.normal(0., .4, 3)
            self.assertGreaterEqual(op.worst(b, "all").value+1.e-12, z.value+np.sum(z.gradient*(b-a)))

    def test_faces(self):
        rng = np.random.default_rng(30)
        for i in (7, 14, 15, 19, 21, 26, 27, 28, 29, 31, 38):
            problem, a = synthetic(rng, i)
            check(problem, a, rng, i, [8])

    def test_dominance(self):
        rng = np.random.default_rng(22)
        for _ in range(5):
            m = 100
            ev = np.repeat(np.arange(m), 4)
            y = rng.normal(size=m)[ev]
            b = y+rng.normal(0., .75, len(y))
            a = b+rng.normal(0., .1, len(y))
            w = rng.uniform(.1, 1., len(y))
            def val(r, kind, **kw):
                return Population(b, y, ev, ev//3, w, 0., r, **kw).worst(a, kind).value
            for kind in ["all", "high", "low"]:
                q = val(.5, kind)
                self.assertLessEqual(val(0., kind), q+1.e-11)
                for control in [dict(hard=True), dict(separate=True), dict(gamma=2.)]:
                    self.assertGreaterEqual(val(.5, kind, **control)+1.e-11, q)

    def test_invalid(self):
        for labels, seq, weights in [([2., 3.], [1, 1], [1, 1]), ([3., 3.], [1, 2], [1, 1]),
                                     ([3., 3.], [1, 1], [0., 1.])]:
            with self.assertRaises(ValueError):
                Population([1., 1.], labels, [3, 3], seq, weights, 0., 1.)
        op = Population([1.], [0.], [3], [7], [1.], 0., 1.)
        with self.assertRaises(ValueError):
            op.worst([np.nan], "low")
        with self.assertRaises(ValueError):
            op.worst([0.], "none")
