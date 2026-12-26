"""Exact checks for the fixed-marginal comparison in docs/wave-margins.md.

Compute an explicit, deliberately loose smoothing-degree bound. No high-degree
polynomial is materialized. The tests also integrate small kernels directly.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import comb

from experiments.wave_order import Experiment, REVEAL, NOISY, check


def bernstein_density(n, k, v):
    """Density of the replacement for an input of rank in cell k."""
    if type(n) is not int or not 0 <= k < n or not 0 <= v <= 1:
        raise ValueError("Invalid kernel input")
    return n*comb(n-1, k)*v**k*(1-v)**(n-1-k)


def distance(e: Experiment, f: Experiment):
    """Largest positive excess in the direction of f, with its leftmost cut."""
    knots = {Q(0), Q(1)}
    for exp in (e, f):
        knots.update(x for x, _ in exp.atoms if x >= 0)
    gap, minus_t = max((f.call(t)-e.call(t), -t) for t in knots)
    return gap, -minus_t


def target():
    """Density 1/225 + (224/225)*7*(1-y)^6. Return p, high-low mean gap, inverse slope bound."""
    a = Q(1, 225)
    p = a/2 + (1-a)/128
    mean = a/2 + (1-a)/8
    high = 3*a/8 + (1-a)*(Q(1, 128)-Q(7, 8*256))
    d = high/p - (mean-high)/(1-p)
    if p != Q(1, 100) or not 0 < d < 1:
        raise ArithmeticError("Wrong marginal")
    return p, d, 1/a


def geometry(task):
    """Smallest cell length and excess-loss slope at the reference."""
    cell = min(task.neutral, task.rest, task.challenge)/2
    kappa = min(1-qp-qm for (_, _, qp), (_, _, qm) in zip(task.law(1), task.law(-1)))
    if min(cell, kappa) <= 0:
        raise ArithmeticError("Empty cell or unidentified median")
    return cell, kappa


def perturbation(z, p, lipschitz, cell, kappa):
    """Uniform excess-risk comparison error, including re-optimizing the benchmark."""
    if type(z) is not int or z < 2 or min(p, lipschitz, cell, kappa) <= 0:
        raise ValueError("Invalid smoothing bound")
    w = Q(1, z)
    a = 2*lipschitz*w**2
    b = lipschitz*w/cell + 10*w + 2*w**2
    flip = 2*w + 2*w**2
    return (2*(a+flip)+b+(2*a+b)/kappa)/p


@dataclass(frozen=True)
class Certificate:
    gap: Q
    cut: Q
    cells: int
    perturb: Q
    success_slack: Q
    violation: Q


def certify(weak, strong):
    gap, cut = distance(weak, strong)
    if gap <= 0:
        raise ValueError("No positive difference")
    p, d, slope = target()
    task, _ = check(weak, strong, cut, p)
    cell, kappa = geometry(task)
    margin = d*task.margin
    if margin != d*p*task.c*gap/4:
        raise ArithmeticError("Wrong scaling")
    # This choice is only an existence certificate. The bound decreases
    # monotonically as z increases. All terms are O(1/z) or smaller.
    for k in range(1, 121):
        z = 10**k
        error = perturbation(z, p, slope, cell, kappa)
        if 2*error < margin:
            return Certificate(gap, cut, z**4, error, margin-error, 2*margin-error)
    raise ArithmeticError("No finite certificate within the digit budget")


if __name__ == "__main__":
    print("marginal", *(str(x) for x in target()))
    for a, b in ((REVEAL, NOISY), (NOISY, REVEAL)):
        s = certify(a, b)
        print("cut", s.cut, "gap", s.gap, "kernel cells", "10^"+str(len(str(s.cells))-1),
              "error bound", float(s.perturb), "success slack", float(s.success_slack),
              "violation", float(s.violation))
