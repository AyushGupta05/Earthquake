"""Use only synthetic files. Test both training classes and the private release."""
from itertools import product
import unittest

import numpy as np

import air_train as study
import cycles


def same(u, v):
    np.testing.assert_allclose(u, v, atol=1e-12, rtol=1e-12)


def rows(m, rng):
    return study.Rows(rng.integers(1, 7, m)*300, rng.integers(0, 4, m),
                      rng.choice([-1., 1.], m))


def choices(v):
    return np.flatnonzero(v >= v.max()-study.TOL)


class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(773)

    def test_dense_objectives(self):
        for m, b in ((4, 1), (6, 3), (16, 4), (48, 6)):
            for _ in range(10):
                train, test = rows(m, self.rng), rows(15, self.rng)
                route = study.setup(m, b, self.rng)
                names, w, group = study.comparisons(train.y, b, route)
                rules = study.Classifier.define(train)
                c = rules.select(names, w, train.y, group, b)
                e = study.Future.from_test(test, 4).evaluate(rules, c)
                # Evaluate every threshold and every lookup explicitly.
                h = 2.*(train.miles[None, :] >= rules.cutoff[:, None])-1
                f = 2.*(test.miles[None, :] >= rules.cutoff[:, None])-1
                a = 100*(f == test.y).mean(axis=1)
                d = np.array(list(product([-1., 1.], repeat=4)))
                d[:, ~np.isin(np.arange(4), train.dest)] = rules.majority
                z = 50+50*(d[:, test.dest]*test.y).mean(axis=1)
                same(e["threshold"]["hindsight"], a.max())
                same(e["lookup"]["hindsight"], z.max())
                for k, v in zip(names, w):
                    same(e["threshold"][k], a[choices(h @ v)].mean())
                    same(e["lookup"][k], z[choices(d[:, train.dest] @ v)].mean())
                gap = np.abs((h > 0).mean(axis=1)-(train.y > 0).mean())
                same(e["threshold"]["unlinked_share"], a[choices(-gap)].mean())
                same(e["lookup"]["fixed_speed"], 100*((test.miles >= 1350) == (test.y > 0)).mean())
                error = np.mean([np.abs((h[:, group == g]-train.y[group == g]).mean(
                    axis=1))/2 for g in range(m//b)], axis=0)
                same(rules.bag_score(train.y, group, b), -error)
                same(e["threshold"]["bag_l1"], a[choices(-error)].mean())

    def test_actual_release(self):
        for m, b in ((12, 3), (64, 8), (1024, 4), (2048, 32)):
            x = rows(m, self.rng)
            r = study.setup(m, b, self.rng)
            names, w, _ = study.comparisons(x.y, b, r)
            inv = np.argsort(r.rows)
            # Restore randomized original coordinates. Neither the service
            # nor the analyst gets the unshuffled positions of both lists.
            right = self.rng.permutation(m)
            p1, p2 = right[r.first[inv]], right[r.second[inv]]
            y = x.y[r.rows][np.argsort(right)]
            features = np.column_stack((x.miles, x.dest))
            candidates = self.rng.choice([-1, 1], (m, 8))
            for k, name in [(2, "first_count"), (256, "marked_count"), (m+2, "cycles_count")]:
                route = cycles.plan(p1, p2, k)
                file = cycles.release(route, candidates, y, self.rng)
                same(cycles.score(file), w[names.index(name)] @ candidates)
                obs = cycles.release_features(route, features, y, self.rng)
                z, sign, weight = cycles.training_data(obs)
                test = np.where(z[:, 0] >= 900, 1., -1.)
                same((test*sign) @ weight, w[names.index(name)] @ np.where(x.miles >= 900, 1., -1.))

    def test_edge_coefficients(self):
        for b in (1, 2, 4, 8):
            n = 16
            route = study.setup(n, b, self.rng)
            p, q, r = [np.eye(n)[u] for u in (route.first, route.second, route.third)]
            mask = p*q
            H = mask.sum()
            known = (n//b-1)/(n-1)
            h = (H-1)/(n-1)
            for y in (np.ones(n), rows(n, self.rng).y):
                names, w, groups = study.comparisons(y, b, route)
                data = dict(zip(names, w[:, route.rows]))
                v = y[route.rows]
                a = v.mean()
                C = np.eye(n)-np.ones((n, n))/n
                for name, W in (("first", p), ("two", p+q), ("three", p+q+r),
                                ("union", (p+q) > 0), ("agree", mask),
                                ("groups", np.kron(np.eye(n//b), np.ones((b, b))))):
                    if name in data:
                        same(data[name], W @ v/max(W.sum(), 1))
                    if name+"_count" in data:
                        scale = known if name == "groups" else h
                        same(data[name+"_count"], C @ W @ C @ v/W.sum()+scale*a/n)
                expect = np.full(n, a/n)
                if np.var(v) > 0:
                    f = np.cov(p @ v, q @ v)
                    if f[0, 1] > 0:
                        expect = ((p+q) @ v/2-a+(f[0, 1]/f[0, 0])*a)/n
                same(data["two_iv"], expect)
                same(data["truth"], v/n)
                same(data["easy"], [((v[i//b*b:i//b*b+b]).sum()-(b-1)*a)/n
                                    for i in range(n)])

    def test_evaluator(self):
        sample = rows(80, self.rng)
        test = rows(23, self.rng)
        a = list(study.panels(sample, test, reps=3, m=32, sizes=(4, 8)))
        self.assertEqual(len(a), 6)
        self.assertEqual(a, list(study.panels(sample, test, reps=3, m=32, sizes=(4, 8))))
        rows_out = list(study.report(4, [v[1:] for v in a if v[0] == 4], m=32))
        self.assertEqual(len(rows_out), 49)
        self.assertTrue(all(r[1] == 8 for r in rows_out))
        self.assertEqual(study.generator(1, 4).random(), study.generator(1, 4).random())


if __name__ == "__main__":
    unittest.main()
