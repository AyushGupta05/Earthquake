"""A finite check on the fixed-threshold comparison in docs/wave-order.md.

All probabilities, endpoint costs and separation margins are rational. The
reference binary outcome is smoothed only through a uniform loss bound.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q


@dataclass(frozen=True)
class Experiment:
    """Posterior mean and mass under the fair prior for a symmetric experiment."""
    atoms: tuple[tuple[Q, Q], ...]

    def __post_init__(self):
        if not isinstance(self.atoms, tuple) or not self.atoms:
            raise ValueError("Finite spectrum required")
        if not all(isinstance(z, Q) and isinstance(w, Q) and -1 <= z <= 1 and w > 0
                   for z, w in self.atoms):
            raise ValueError("Rational signed posterior means and positive probabilities required")
        p = dict(self.atoms)
        if (len(p) != len(self.atoms) or sum(p.values()) != 1 or
                any(p.get(-z) != w for z, w in p.items())):
            raise ValueError("Expected a symmetric probability measure without duplicates")

    def call(self, t):
        return sum(w*max(Q(0), z-t) for z, w in self.atoms)

    def conditional(self, sign):
        if sign not in (-1, 1):
            raise ValueError("Unknown sign")
        return [(z, w*(1+sign*z)) for z, w in self.atoms]


REVEAL = Experiment(((Q(-1), Q(1, 10)), (Q(0), Q(4, 5)), (Q(1), Q(1, 10))))
NOISY = Experiment(((Q(-1, 2), Q(1, 2)), (Q(1, 2), Q(1, 2))))


@dataclass(frozen=True)
class Task:
    p: Q
    c: Q
    t: Q
    a: Q
    eta: Q
    r: Q
    alpha: Q
    beta: Q
    gamma: Q
    neutral: Q
    challenge: Q
    rest: Q

    @property
    def margin(self):
        return self.p*self.alpha*self.eta

    @property
    def epsilon(self):
        return self.margin/4

    def law(self, sign):
        """Each row is (observation, mass, high conditional probability)."""
        if sign not in (-1, 1):
            raise ValueError("Unknown direction")
        return (("neutral", self.neutral, self.p*self.beta/self.neutral),
                ("rest", self.rest, self.p*self.gamma/self.rest),
                (1, self.challenge/2, (1+sign)/(2*(1+self.r))),
                (-1, self.challenge/2, (1-sign)/(2*(1+self.r))))


def construct(weaker, stronger, t, p=Q(1, 100), c=Q(1, 20)):
    """Names refer only to a strict ordering at t, not global dominance."""
    if not (all(isinstance(v, Q) for v in (t, p, c)) and
            0 <= t < 1 and 0 < p <= Q(1, 4) and 0 < c <= Q(1, 2)):
        raise ValueError("Outside proof domain")
    lo, hi = weaker.call(t), stronger.call(t)
    if lo >= hi:
        raise ValueError("No strict witness at this threshold")
    a = sum(w for z, w in stronger.atoms if z > t)
    eta = (hi-lo)/2
    r = t+(hi+lo)/(2*a)
    alpha = c/2
    beta = c-alpha*(1+r)*a
    gamma = 1-alpha-beta
    neutral = 2*p*beta+p*alpha*eta
    challenge = 2*p*alpha*(1+r)
    task = Task(p, c, t, a, eta, r, alpha, beta, gamma, neutral, challenge, 1-neutral-challenge)
    if not (t < r < 1 and alpha < beta and gamma > 0 and task.rest > 2*p*gamma*(1+r)):
        raise ArithmeticError("Invalid stratum")
    return task


def signed(task, exp, sign):
    """Same deterministic policy for the two possible directions."""
    risk = miss = Q(0)
    for z, w in exp.conditional(sign):
        for kind, mass, q in task.law(sign):
            active = kind == "neutral" or (kind in (-1, 1) and z*kind > task.t)
            risk += w*mass*((1-q) if active else q)
            if not active:
                miss += w*mass*q
    return risk, miss/task.p


def best_dual(task, exp):
    """Minimize R-p+weight*(T-(1-c)) over every binary-outcome policy.

    For each training signal and test input an absolute-error objective is
    affine in the action on [0,1]. Either endpoint is therefore optimal.
    """
    weight = 2*task.p*(task.r-task.t)/(1+task.t)
    base = task.p + weight*(1-task.c)
    result = Q(0)
    left, right = task.law(-1), task.law(1)
    for z, mass in exp.atoms:
        for (_, prob, q0), (_, _, q1) in zip(left, right):
            h = ((1-z)*q0+(1+z)*q1)/2
            result += mass*prob*min(1-h, h*(1+weight/task.p))
    return result-base


def check(weaker, stronger, t, p=Q(1, 100), c=Q(1, 20)):
    task = construct(weaker, stronger, t, p, c)
    for sign in (-1, 1):
        if signed(task, stronger, sign) != (p-task.margin, 1-c-task.margin/p):
            raise ArithmeticError("Incorrect successful policy")
    dual = best_dual(task, weaker)
    if dual < 2*task.margin*(1+task.r)/(1+t):
        raise ArithmeticError("Incorrect lower bound")
    weight = 2*p*(task.r-t)/(1+t)
    if not (3*task.epsilon < task.margin and 3*task.epsilon*(1+weight) < dual):
        raise ArithmeticError("Margins lost under smoothing")
    return task, dual


if __name__ == "__main__":
    for weak, strong, cut in ((REVEAL, NOISY, Q(0)), (NOISY, REVEAL, Q(1, 2))):
        spec, gap = check(weak, strong, cut)
        print("cut", cut, "a", spec.a, "eta", spec.eta, "r", spec.r,
              "overall saving", spec.margin, "tail surplus", spec.margin/spec.p,
              "dual gap", gap, "smoothing width", spec.epsilon)
