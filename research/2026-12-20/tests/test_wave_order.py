"""Finite deterministic checks for the comparison of information."""
import itertools
import unittest
from fractions import Fraction as Q

from experiments import wave_order as order


def brute_dual(task, exp):
    vals = [z for z, _ in exp.atoms]
    inputs = [x for x, _, _ in task.law(1)]
    idx = {v: i for i, v in enumerate(itertools.product(vals, inputs))}
    weight = 2*task.p*(task.r-task.t)/(1+task.t)
    cost = [[Q(0), Q(0)] for _ in idx]
    for sign in (-1, 1):
        for z, w in exp.conditional(sign):
            for x, mass, q in task.law(sign):
                record = cost[idx[z, x]]
                record[0] += w*mass*q*(1+weight/task.p)/2
                record[1] += w*mass*(1-q)/2
    optimum = min(sum(cost[i][x] for i, x in enumerate(policy))
                  for policy in itertools.product((0, 1), repeat=len(cost)))
    return optimum-task.p-weight*(1-task.c)


class Order(unittest.TestCase):
    def test_binary_dual(self):
        for weak, strong, cut in ((order.REVEAL, order.NOISY, Q(0)),
                                  (order.NOISY, order.REVEAL, Q(1, 2))):
            task, dual = order.check(weak, strong, cut)
            self.assertEqual(dual, brute_dual(task, weak))
            mult = 2*task.p*(task.r-task.t)/(1+task.t)
            lower = 2*task.margin*(1+task.r)/(1+task.t)
            self.assertEqual(dual, lower + min(task.margin, mult*task.beta))
            self.assertLess(brute_dual(task, strong), 0)
            for s in (-1, 1):
                risk, high = order.signed(task, strong, s)
                self.assertLess(risk+3*task.epsilon, task.p)
                self.assertLess(high+3*task.epsilon, 1-task.c)

    def test_finite_witnesses(self):
        cases = []
        for z in (Q(1, 4), Q(2, 3), Q(1)):
            for w in (Q(1, 20), Q(1, 8), Q(1, 4)):
                cases.append(order.Experiment(((-z, w), (Q(0), 1-2*w), (z, w))))
        cases.append(order.Experiment(((Q(0), Q(1)),)))
        done = 0
        for a, b in itertools.combinations(cases, 2):
            for t in (Q(0), Q(1, 4), Q(1, 3), Q(2, 3), Q(9, 10)):
                for x in (a, b):
                    self.assertEqual(x.call(-t)-x.call(t), t)
                if a.call(t) == b.call(t):
                    continue
                weak, strong = sorted((a, b), key=lambda x: x.call(t))
                for p, c in ((Q(1, 4), Q(1, 2)), (Q(1, 1000), Q(1, 20))):
                    task, _ = order.check(weak, strong, t, p, c)
                    for s in (1, -1):
                        law = task.law(s)
                        self.assertEqual(sum(m for _, m, _ in law), 1)
                        self.assertEqual(sum(m*q for _, m, q in law), p)
                        for _, m, q in law:
                            self.assertGreater(m, 0)
                            self.assertTrue(0 <= q <= 1)
                    for (_, _, q0), (_, _, q1) in zip(task.law(-1), task.law(1)):
                        self.assertLess(q0+q1, 1)
                    done += 1
        self.assertGreater(done, 150)

    def test_garbling(self):
        # An extra erasure loses convex posterior information.
        strong = order.REVEAL
        weak = order.Experiment(((Q(-1), Q(1, 20)), (Q(0), Q(9, 10)), (Q(1), Q(1, 20))))
        for j in range(-10, 11):
            self.assertGreaterEqual(strong.call(Q(j, 10)), weak.call(Q(j, 10)))
        with self.assertRaises(ValueError):
            order.construct(strong, weak, Q(1, 2))

    def test_exclusions(self):
        for atoms in (((Q(1), Q(1)),), ((Q(-1), Q(1, 2)),), ((Q(0), 1.0),),
                      ((Q(0), Q(1, 2)), (Q(0), Q(1, 2)))):
            with self.assertRaises(ValueError):
                order.Experiment(atoms)
        for t, p, c in ((Q(-1), Q(1, 8), Q(1, 8)), (Q(0), Q(1, 3), Q(1, 2)),
                        (Q(0), Q(1, 4), Q(0))):
            with self.assertRaises(ValueError):
                order.construct(order.REVEAL, order.NOISY, t, p, c)
