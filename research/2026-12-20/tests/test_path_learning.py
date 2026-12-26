import itertools
import unittest

import numpy as np

from experiments import path_learning as learner
from experiments import universal_rank as oracle
from experiments.universal_checks import direct, scenario


class PathLearner(unittest.TestCase):
    def test_response_exhaustive(self):
        rng = np.random.default_rng(221)
        left, right = np.array([0, 1, 1, 3]), np.array([2, 3, 4, 4])
        for _ in range(12):
            mass = rng.uniform(.1, 1., (4, 5))
            mass *= (left[:, None] <= np.arange(5)) & (right[:, None] >= np.arange(5))
            mass /= mass.sum(1, keepdims=True)
            w = rng.dirichlet(np.ones(4))
            q = np.sort(rng.choice([0., .3, .8, 1.], 5))
            tau = rng.choice([0., .35, .6, 1.], (4, 9))
            chosen = learner.best_response(mass, tau, w, left, right)
            self.assertTrue((np.diff(chosen, axis=1) >= 0).all())
            for indices, t in zip(chosen, tau.T):
                def value(index):
                    z = q[index]
                    d = np.sum(abs(z[:, None]-q)*mass, axis=1)
                    return np.sum(w*(d+(1.-2.*t)*z))
                best = min(value(list(x)) for x in itertools.combinations_with_replacement(range(5), 4))
                self.assertAlmostEqual(value(indices), best)

    def test_trees(self):
        rng = np.random.default_rng(127)
        for n in (1, 3, 4, 15, 16, 99, 513):
            means = np.array([0., .01, .43, .5, .5, 1.])
            l, r = np.array([0, 0, 2, 3, 4]), np.array([1, 4, 3, 5, 5])
            tree = learner.Tree(means, l, r, n, .5)
            for _ in range(10):
                p = tree.laws()
                y = rng.normal(size=p.shape)*10.
                self.assertTrue((p >= 0.).all())
                np.testing.assert_allclose(p.sum(1), 1.)
                good = (tree.points >= l[:, None]) & (tree.points <= r[:, None])
                self.assertTrue((p[~good] == 0.).all())
                np.testing.assert_allclose(tree.update(y), np.sum(y*p, axis=1), atol=1.e-13)

    def test_defect_and_support(self):
        rng = np.random.default_rng(320)
        for seed in range(12):
            d, bands = scenario(seed, 2+seed % 2, 9, 4)
            ideal = oracle.fit(d, bands).issue(d)
            np.testing.assert_allclose(learner.defect(d, bands, ideal), 0., atol=1.e-11)
            lam = rng.uniform(.01, 4., d.classes)
            exact, _ = direct(d, bands, lam, 0.)
            fit = learner.fit(d, bands, rng.integers(0, 9, 84))
            trained = fit.issue(d)
            arbitrary = oracle.Distribution(
                tuple(i+np.sort(rng.random(q.shape), axis=1) for i, q in enumerate(ideal.atoms)),
                ideal.weights, ideal.probs, ideal.key)
            for model in (ideal, trained, arbitrary):
                limit = np.sum(lam*learner.defect(d, bands, model))
                for upper in (True, False):
                    gain = d.gains(bands, model.median(lam, upper))
                    self.assertLessEqual(exact-np.sum(gain*lam), limit+1.e-8)
            for x, y in zip(trained.atoms, fit.issue(d.part([3])).atoms):
                np.testing.assert_allclose(x[3:4], y)
            if seed % 6 == 2:
                for x, y in zip(ideal.atoms, trained.atoms):
                    np.testing.assert_allclose(x, y)

    def test_tied_infinite_keys(self):
        q = np.tile([0., 1.], (3, 1))
        d = oracle.Design([1., 0., .5], [[1., 0.], [1., 0.], [.75, .25]], (q, q+1.))
        b = (oracle.Band.unrestricted(1),)*2
        z = oracle.fit(d, b).issue(d)
        np.testing.assert_allclose(learner.defect(d, b, z), 0., atol=1.e-11)
        for n in (2, 8, 32):
            y = learner.fit(d, b, np.arange(n) % 3).issue(d)
            self.assertTrue(np.isfinite(learner.defect(d, b, y)).all())

    def test_invalid(self):
        d, b = scenario(0, 2, 5, 8)
        for draw in ([0], [1, -1], [1., 2.], [0, 5]):
            with self.assertRaises(ValueError):
                learner.fit(d, b, draw)
        with self.assertRaises(ValueError):
            learner.fit(d, b[1:], [0, 1])
        with self.assertRaises(ValueError):
            learner.fit(d, (oracle.Band.unrestricted(2),)*2, [0, 1])
        z = oracle.fit(d, b).issue(d)
        z.atoms[0][0] = -1.
        with self.assertRaises(ValueError):
            learner.defect(d, b, z)
