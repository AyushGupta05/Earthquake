import unittest

import numpy as np

from experiments import transport_fit as tf
from experiments.transport_checks import small


class FitTest(unittest.TestCase):
    def test_common_beats_separate(self):
        def risks(mode):
            return tf.Risk([.5, 3.5], [[1.5], [-1.5]], [2., 2.], [8, 8],
                           [1, 1], 1., 1., mode)
        spec = tf.Design(("mix",), False, False)
        a = risks("shared")
        self.assertAlmostEqual(a.evaluate([1.]).values[0], -.5)
        b = risks("separate")
        self.assertAlmostEqual(b.evaluate([1.]).values[0], .5)
        for r, target in ((a, -.5), (b, -.5)):
            # A smaller update than the proposed full step can work in both cases.
            first, second = tf.Frontier(r, spec).solve()
            self.assertAlmostEqual(first.values[0], target)
            self.assertAlmostEqual(second.values[1], target)

    def test_controller(self):
        p = np.array([2., 3., 3.5, 4., 6.])
        points = dict(pool=p, ordinary=p-1., high=p+2.)
        task = tf.Task(tf.Design(("ordinary", "high")))
        coef = [1., 0., -1., 0., 1., 1.]
        out = tf.predict(task, points, 5., .4, coef)
        np.testing.assert_allclose(out, p+np.array([-1.1, -1.1, .5, 2.1, 2.1]))
        with self.assertRaises(ValueError):
            tf.predict(task, points, 5., .4, [1., .1, 0., 0., 0., 0.])
        with self.assertRaises(ValueError):
            tf.predict(task, points, 5., .4, [1.])

    def test_conditional_oracle(self):
        p = np.array([4., 3., 1., 2.])
        y = np.array([5., 5., 6., 4.])
        event = np.array([3, 3, 1, 9])
        w = np.array([1., 3., 1., 1.])
        x = np.array([[.5], [-.5], [1.], [-1.]])
        def values(mode):
            return tf.Risk(p, x, y, event, w, 5., 1., mode).evaluate([1.]).values
        self.assertAlmostEqual(values("fixed")[1], .2)
        self.assertAlmostEqual(values("shared")[1], 1./6.)
        self.assertAlmostEqual(values("nominal")[1], 0.)
        self.assertAlmostEqual(values("separate")[1], .3)
        self.assertGreaterEqual(values("separate")[0], values("shared")[0])

    def test_small_problems(self):
        rng = np.random.default_rng(8933)
        for j in [0, 1, 2, 31, 95, 128, 162, 190, 251, 255, 320, 415, 475]:
            small(rng, j)

    def test_slopes(self):
        rng = np.random.default_rng(266)
        event = np.repeat(np.arange(16), 5)
        y = np.round(rng.uniform(-2., 2., 16)[event], 1)
        p = y+rng.normal(size=len(y))
        x = rng.normal(size=(len(p), 3))
        w = rng.uniform(.1, 3., len(p))
        for mode in ("fixed", "shared", "separate", "nominal"):
            risk = tf.Risk(p, x, y, event, w, 0., .5, mode)
            a = rng.uniform(-1., 1., 3)
            score = risk.evaluate(a)
            for _ in range(30):
                b = rng.uniform(-1., 1., 3)
                lower = score.values+tf.linear(score.slopes, b-a)
                self.assertTrue((risk.evaluate(b).values >= lower-1.e-10).all())

    def test_empty(self):
        spec = tf.Design((), False)
        r = tf.Risk([1., 2.], [[.1], [.1]], [3., 3.], [0, 0], [2., 3.], 5., 1., "shared")
        self.assertFalse(r.possible)
        for p in tf.Frontier(r, spec).solve():
            np.testing.assert_array_equal(p.beta, [0.])
        with self.assertRaises(ValueError):
            r.evaluate([1.])

    def test_every_design(self):
        rng = np.random.default_rng(344)
        event = np.repeat(np.arange(30), 5)
        y = rng.integers(20, 60, size=30)[event]/10.
        w = rng.uniform(.1, 1., size=len(y))
        bank = {k:y+rng.normal(0., .25, len(y)) for k in ("pool", *tf.ALL)}
        for task in tf.TASKS.values():
            scale, (first, second) = tf.fit(task, bank, y, event, w, 5., 10.)
            self.assertLessEqual(first.values[1], tf.FEAS)
            self.assertLessEqual(second.values[0], .5*first.values[0]+tf.FEAS)
            a = tf.predict(task, bank, 5., scale, second.beta)
            one = tf.predict(task, {k:x[[13]] for k, x in bank.items()}, 5., scale, second.beta)
            self.assertAlmostEqual(one[0], a[13])

    def test_steep(self):
        # The all-record cost of a unit of high-label gain is of order .0001.
        # An allowance of 1e-8 on the cap would change the optimum by .0001.
        design = tf.Design(("mix", "high"), False, False)
        r = tf.Risk([1., 3.], [[-1.e-4, 0.], [0., 1.]], [0., 5.], [1, 2],
                    [1., 1.e-5], 4., 0., "shared")
        u, v = tf.Frontier(r, design).solve()
        self.assertAlmostEqual(u.values[0], -1.e-4/1.00001, places=10)
        self.assertAlmostEqual(v.values[1], -5./9., places=7)
        self.assertLessEqual(v.values[0], .5*u.values[0]+1.e-13)
        self.assertLessEqual(v.lower, -5./9.+1.e-10)
        self.assertLessEqual(-5./9.-v.lower, tf.GAP)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            tf.Task(mode="fake")
        with self.assertRaises(ValueError):
            tf.Design(("mix", "mix"))
        with self.assertRaises(ValueError):
            tf.Design(("nonexistent",))
        with self.assertRaises(ValueError):
            tf.Risk([1., 2.], [[.1], [.1]], [3., 2.], [0, 0], [2., 3.], 5., 1., "shared")
        with self.assertRaises(ValueError):
            tf.fit(tf.Task(), {}, [], [], [], 5., 11.)
