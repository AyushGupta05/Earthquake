"""Independent graph, dense score, shuffle and exact-law checks."""
from dataclasses import replace
from itertools import permutations
from math import factorial
import unittest

import numpy as np

import cycles as api
import cycle_study as sim
import exact_cycles as exact


def graph(*maps):
    # Follow both orientations with a literal graph search.
    n = len(maps[0])
    adj = [set() for i in range(n)]
    for perm in maps:
        for i, j in enumerate(perm):
            adj[i].add(j)
            adj[j].add(i)
    parts = []
    seen = set()
    for a in range(n):
        if a in seen:
            continue
        part = set()
        stack = [a]
        while stack:
            i = stack.pop()
            if i not in part:
                part.add(i)
                stack.extend(adj[i]-part)
        parts.append(sorted(part))
        seen.update(part)
    return sorted(parts, key=lambda p: (-len(p), p[0]))


def dense(parts, n, k):
    a = np.eye(n)
    for p in parts[:max(0, k-2)]:
        a[np.ix_(p, p)] = 1.
    return a


def value(x, y, a, count):
    m = len(y)
    return (((x-x.mean(axis=0)).T @ a @ (y-y.mean()))/a.sum()
            +x.mean(axis=0)*y.mean()*(count-1)/(m-1))


def same(u, v):
    np.testing.assert_allclose(u, v, atol=2e-13, rtol=1e-13)


class CyclesTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4917)

    def test_graph(self):
        perms = list(permutations(range(4)))
        for u in perms:
            for v in [None, *perms]:
                maps = (np.array(u),) if v is None else (np.array(u), np.array(v))
                expected = np.empty(4, int)
                for p in graph(*maps):
                    expected[p] = p[0]
                np.testing.assert_array_equal(api.components(*maps), expected)

    def test_marked(self):
        # Arbitrary proposals and margins. Compare to the explicit edge set
        # in original positions, including K=1 and odd H.
        for n in (2, 3, 6, 17, 50):
            for _ in range(24):
                first, second, third = (self.rng.permutation(n) for _ in range(3))
                x = self.rng.choice([-1, 1], (n, 7))
                y = self.rng.choice([-1, 1], n)
                h = np.count_nonzero(first == second)
                cycles = graph(np.argsort(first)[second])
                orbits = graph(np.argsort(first)[second], np.argsort(first)[third])
                for k in (1, 2, 3, 5, n+3):
                    route = api.plan(first, second, k)
                    file = api.release(route, x, y, self.rng)
                    self.assertLess(route.marks.max(), k)
                    self.assertFalse(np.shares_memory(file.marks, route.marks))
                    self.assertFalse(np.shares_memory(file.paired_predictions, x))
                    same(np.sort(np.r_[file.paired_labels, file.extra_labels]), np.sort(y))
                    w = dense(cycles, n, k)
                    if k == 1:
                        w[n-h//2:] = 0
                    same(api.score(file), value(x, y[first], w, h-h%2 if k == 1 else h))
                    route = api.orbit_plan(first, second, third, k)
                    file = api.release(route, x, y, self.rng)
                    same(api.orbit_vote(file), x.T @ dense(orbits, n, k+1) @ y[first])
                    with self.assertRaises(ValueError):
                        api.score(file)

    def test_real_shuffles(self):
        for task in ("sign", "pool"):
            for G, b in ((4, 2), (8, 4), (4, 7), (8, 8), (32, 32)):
                args = sim.draw(task, G, b, self.rng)
                x, y, q, r, order, _ = args
                scores = sim.scores(task, b, *args)
                # Original left rank is independent random order. Original
                # right coordinates can be any permutation of aligned rows.
                p = self.rng.permutation(len(y))
                inv = np.argsort(order)
                first, second, third = p[inv], p[q[inv]], p[r[inv]]
                z, target = x[:, inv].T, y[np.argsort(p)]
                for k in (*sim.SYMBOLS, len(order)+2):
                    route = api.plan(first, second, k)
                    file = api.release(route, z, target, self.rng)
                    key = "cycles" if k == len(order)+2 else f"k{k}"
                    same(api.score(file), scores[key+"_count"])
                route = api.orbit_plan(first, second, third, len(y)+1)
                file = api.release(route, z, target, self.rng)
                s = np.bincount(file.marks)
                same(api.orbit_vote(file)/(s[0]+sum(s[1:]**2)), scores["orbits"])

    def test_richer(self):
        for b in (1, 2, 3, 4, 8, 16):
            G = 4
            m = b*G
            args = sim.draw("pool", G, b, self.rng)
            x, y, q, r, _, true = args
            v = sim.scores("pool", b, *args)
            h = np.count_nonzero(q == np.arange(m))
            w = np.eye(m)+np.eye(m)[q]
            common = (w == 2).astype(float)
            for name, a in [("first", np.eye(m)), ("two", w),
                            ("union", np.minimum(w, 1.)),
                            ("frequency", np.eye(m)+common),
                            ("agree", common)]:
                same(v[name], x @ a @ y/max(1, a.sum()))
                if name+"_count" in v:
                    same(v[name+"_count"], value(x.T, y, a, h))
                if name+"_true_count" in v:
                    same(v[name+"_true_count"], value(x.T, y, a, G))
            a = dense(graph(q), m, m+2)
            same(v["cycles_true_count"], value(x.T, y, a, G))
            same(v["orbits_count"], value(x.T, y, dense(graph(q, r), m, m+2), h))
            a = np.kron(np.eye(G), np.ones((b, b)))
            same(v["groups_count"], value(x.T, y, a, G))
            same(v["groups"], x @ a @ y/a.sum())
            same(v["easy"], x @ (a @ y-(b-1)*y.mean())/m)
            same(v["bag_l1"], -np.abs(x @ a-y @ a).mean(axis=1)/b)
            same(v["truth"], 2*(x == y[true]).mean(axis=1)-1)
            same(v["k2_count"], v["first_count"])

    def test_varying_sizes(self):
        for m in (2, 5, 31):
            for _ in range(8):
                p, q, r = (self.rng.permutation(m) for _ in range(3))
                x = self.rng.choice([-1, 1], (m, 3))
                y = self.rng.choice([-1, 1], m)
                y0 = y[p]-y.mean()
                for other in (None, r):
                    maps = (np.argsort(p)[q],)
                    if other is not None:
                        maps += (np.argsort(p)[other],)
                    w = dense(graph(*maps), m, m+2)
                    h = np.count_nonzero(q == p)
                    estimate = (m+h)/2
                    if other is not None:
                        w /= w.sum(axis=1)[:, None]
                        estimate = h
                    coeff = (m*estimate-w.sum())/(m-1)
                    target = ((x-x.mean(axis=0)).T @ w @ y0+coeff*x.mean(axis=0)*y.mean())/m
                    same(x.T @ api.direct_weights(p, q, y, other), target)

    def test_exact_tie_and_training(self):
        p = np.arange(6)
        q = np.array([0, 1, 3, 4, 5, 2])
        x = np.array([[-1], [-1], [1], [1], [1], [1]])
        y = np.array([1, -1, 1, -1, 1, -1])
        for k in (1, 2, 3, 10):
            route = api.plan(p, q, k)
            file = api.release(route, x, y, self.rng)
            z, s, w = api.training_data(file)
            same(api.score(file), z.T @ (s*w))
            if k > 1:
                self.assertEqual(api.score(file)[0], 0.)
            with self.assertRaises(ValueError):
                api.choose(file, self.rng, -1.)

    def test_direct_equal_and_profile_scores(self):
        for m in (1, 3, 17, 32, 60):
            p, q = self.rng.permutation(m), self.rng.permutation(m)
            x = self.rng.choice([-1, 1], (m, 11))
            y = self.rng.choice([-1, 1], m)
            all_cycles = api.plan(p, q, m+2)
            file = api.release(all_cycles, x, y, self.rng)
            z = api.equal_weights(p, q, y)
            same(x.T @ z, api.score(file))
            training = api.release_features(all_cycles, np.arange(m)[:, None], y, self.rng)
            ids, labels, w = api.training_data(training)
            same(z[ids[:, 0]], labels*w)

        # The two calibrations genuinely differ even for feasible b=2 files.
        p = np.arange(6)
        q = np.array([1, 0, 3, 2, 5, 4])
        y = [1, 1, 1, 1, -1, -1]
        x = np.tile([1, -1], (6, 1))
        same(x.T @ api.equal_weights(p, q, y), [-1/15, 1/15])
        same(x.T @ api.direct_weights(p, q, y), [1/15, -1/15])
        file = api.release(api.plan(p, q, 5), x, y, self.rng)
        self.assertEqual(api.choose(file, self.rng), 1)

    def test_zero_weight_and_large_integer(self):
        p = np.arange(10)
        q = [1, 2, 3, 4, 0, 6, 7, 5, 8, 9]
        y = [-1]*7+[1, -1, 1]
        self.assertEqual(api.equal_weights(p, q, y)[8], 0.)
        f = api.release_features(api.plan(p, q, 4), p[:, None], y, self.rng)
        ids, _, w = api.training_data(f)
        self.assertEqual(w[ids[:, 0] == 8].item(), 0.)
        # Trigger the arbitrary-precision coefficient path without dense W.
        m = 40_000
        p = np.arange(m)
        y = self.rng.choice([-1, 1], m)
        z = api.equal_weights(p, p, y)
        np.testing.assert_array_equal(z, y/m)
        # Exact choice should discriminate large equal-looking float scores.
        from unittest.mock import patch
        with patch.object(api, "_scores", return_value=([10**25, 10**25+1], 10**26)):
            for _ in range(16):
                self.assertEqual(api.choose(None, self.rng), 1)

    def test_population(self):
        same(.25*sim.SENS+.75*(1-sim.FPR), sim.POP[:-2])
        self.assertEqual(len(sim.POP), 18)
        self.assertEqual((sim.POP == sim.POP.max()).sum(), 4)
        self.assertTrue((sim.FPR >= 0).all() and (sim.FPR <= 1).all())
        tie = np.zeros(len(sim.POP))
        tie[-2] = 1
        tie[3] = 1-1.5*sim.TOL
        same(sim.losses("pool", {"tie": tie}), [[100*3/128, 50.]])
        same(sim.losses("sign", {"zero": np.array([0.])}), [[50.]])

    def test_invalid(self):
        for bad in ([0, 0], [-1, 1], [True, False], [1., 0.], [0, 1, 2]):
            with self.assertRaises(ValueError):
                api.plan([0, 1], bad, 2)
        with self.assertRaises(ValueError):
            api.plan([0, 1], [0, 1], 0)
        route = api.plan([0], [0], 1)
        with self.assertRaises(ValueError):
            api.release(route, [[1]], [0], self.rng)
        f = api.release(route, [[1]], [-1], self.rng)
        self.assertEqual(api.choose(f, self.rng), 0)
        with self.assertRaises(ValueError):
            api.score(replace(f, marks=np.array([1111111])))
        with self.assertRaises(ValueError):
            api.orbit_vote(f)

    def test_truth_law(self):
        for b in range(1, 6):
            for u in range(b+1):
                for v in range(b+1):
                    brute = sum(3**sum((i < u) == (p[i] < v) for i in range(b))
                                for p in permutations(range(b)))
                    self.assertEqual(exact.group_mass(b, u, v), brute)
            self.assertEqual(exact.group_mass(b, b, b), factorial(b)*3**b)
        for b in range(1, 5):
            err = exact.errors(2, b, exact.on_group(b))
            if b <= 2:
                self.assertEqual(err["cycles"], err["union"])
            if b == 1:
                self.assertEqual(err["groups_opt"], err["first"])
            else:
                self.assertLess(err["two_opt"], err["cycles"])


if __name__ == "__main__":
    unittest.main()
