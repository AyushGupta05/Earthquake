import unittest

import numpy as np
import pandas as pd

from experiments import rank_games as games
from experiments import rank_population as population
from experiments.rank_learning import Forest, learn


class RankLearner(unittest.TestCase):
    def test_history(self):
        for mode in (1, 2, 3):
            p, prob = population.arbitrary(mode)
            rng = np.random.default_rng(mode)
            sample = rng.choice(len(prob), 154, p=prob)
            z = learn(p, sample, trace=True)
            full = z.policy.predict(p.knots, p.anchor, p.score, p.private)
            single = z.policy.predict(p.knots[:1], p.anchor[:1], p.score[:1], p.private[:1])
            self.assertAlmostEqual(full[0], single[0])
            decisions, payoffs = [], []
            for i, law in zip(sample[77:], z.trace):
                self.assertGreaterEqual(law.min(), -1.e-12)
                self.assertAlmostEqual(law.sum(), 1.)
                total = np.cumsum(law)[:-1]
                self.assertTrue(np.all(total >= p.band.lower-1.e-12))
                self.assertTrue(np.all(total <= p.band.upper+1.e-12))
                rule = games.Rule((1.-2.*total).clip(-1., 1.), np.full(len(total), .5))
                x = rule.predict(p.knots, p.anchor, p.score, p.private)
                decisions.append(x)
                def value(v):
                    e, a = p.private[i], p.anchor[i]
                    g = np.sum(law*(abs(p.knots[i]-a)-abs(p.knots[i]-v)))
                    return p.mass[i]*((1.-e)*g-e*abs(a-v)+p.score[i]*(a-v))
                payoff = value(x[i])
                payoffs.append(payoff)
                self.assertAlmostEqual(payoff, max(value(v) for v in [p.anchor[i], *p.knots[i]]))
            np.testing.assert_allclose(np.mean(decisions, axis=0), full, atol=1.e-12)
            self.assertAlmostEqual(np.mean(payoffs), z.earned)

    def test_previsible(self):
        p, _ = population.arbitrary(3)
        a = np.arange(64)%len(p.mass)
        b = a.copy()
        b[-10:] = a[-10:][::-1]
        first = learn(p, a, trace=True)
        second = learn(p, b, trace=True)
        np.testing.assert_array_equal(first.trace[:23], second.trace[:23])

    def test_partition(self):
        p, _ = population.step(16)
        for size, limit in ((1, 1), (3, 1), (4, 2), (15, 2), (16, 4), (64, 8)):
            z = Forest(p.knots.mean(0), p.band, size)
            self.assertEqual(len(z.leaves), limit)
            q = z.law()
            self.assertAlmostEqual(np.sum(q), 1.)
            self.assertAlmostEqual(z.update(np.ones(len(q))), 1.)
            np.testing.assert_array_equal(z.law(), q)
        with self.assertRaises(ValueError):
            Forest(np.ones(4), p.band, 3)

    def test_no_choice(self):
        b = games.Band([.25, .75], [.25, .75])
        p = games.Problem([[0., .5, 1.], [0., .5, 1.]], [.1, .9], [1., 1.],
                          [-.5, .5], 0., b)
        z = learn(p, trace=True)
        np.testing.assert_allclose(z.trace, [[.25, .5, .25]])
        np.testing.assert_allclose(z.policy.predict(p.knots, p.anchor, p.score), [.75, .25])

    def test_separation(self):
        self.assertLess(population.truncation(0)["upper"], -.039)
        self.assertLess(population.truncation(8)["upper"], -.025)
        self.assertGreater(population.lower_bound(2048)["scaled"], .05)
        for m in (4, 8, 16):
            p, prob = population.step(m)
            x = population.evaluate(p, prob, 6*m, 7, "step", m)
            self.assertAlmostEqual(x["value"], 1./(24.*m))
            self.assertLessEqual(x["original"], x["upper_all_optima"]+1.e-12)

    def test_rates_with_missing_cases(self):
        p, prob = population.step(8)
        rows = [population.evaluate(p, prob, 48, seed, "step", 8) for seed in range(8)]
        z, prior = population.two(8, -1)
        examples = [population.evaluate(z, prior, 8, seed, "two", 1) for seed in range(2)]
        frame = pd.DataFrame(rows+examples)
        table = population.summarize(frame).set_index("kind")
        self.assertEqual(table.loc["step", "negative"], np.mean(frame.original.iloc[:8] < 0.))
        self.assertEqual(table.loc["step", "forced_negative"],
                         np.mean(frame.upper_all_optima.iloc[:8] < 0.))
        self.assertTrue(np.isnan(table.loc["two", "forced_negative"]))

    def test_bad_input(self):
        p, _ = population.two(10, -1)
        for sample in ([], [0], [1, 3], [0., .3], [-1, 0]):
            with self.assertRaises(ValueError):
                learn(p, sample)
        p.mass[0] = 2.
        with self.assertRaises(ValueError):
            learn(p)
