"""P89. Minimax calibration of deterministic mixtures under absolute loss."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from experiments.cut_mixture import Mixture, count
from experiments.cut_oracle import LinearOracle
from experiments.proximal import pairs, vectors


@dataclass(frozen=True)
class Solution:
    model: Mixture
    value: float
    lower: float
    iterations: int
    columns: int
    rows: int
    converged: bool

    @property
    def gap(self):
        return max(0., self.value-self.lower)


def _probability(vector):
    if (not np.isfinite(vector).all() or vector.min() < -1.e-7
            or abs(vector.sum()-1.) > 1.e-7):
        raise ArithmeticError("Invalid probability from restricted master")
    p = np.maximum(vector, 0.)
    return p / p.sum()


def saddle(matrix):
    """Both strategies for a finite loss game. Rows maximize and columns minimize."""
    r, c = matrix.shape
    if not r or not c or not np.isfinite(matrix).all():
        raise ValueError("Empty or nonfinite payoff")
    fit = linprog(np.r_[np.zeros(c), 1.],
                  A_ub=np.column_stack((matrix, -np.ones(r))), b_ub=np.zeros(r),
                  A_eq=np.r_[np.ones(c), 0.][None, :], b_eq=[1.],
                  bounds=[(0., None)]*c + [(None, None)], method="highs",
                  options=dict(dual_feasibility_tolerance=1.e-9,
                               primal_feasibility_tolerance=1.e-9))
    if not fit.success:
        raise ArithmeticError(fit.message)
    x = _probability(fit.x[:-1])
    z = _probability(-fit.ineqlin.marginals)
    # Keep these small checks on the same reduction path as column pricing.
    upper = np.einsum("ij,j->i", matrix, x).max()
    lower = np.einsum("i,ij->j", z, matrix).min()
    if not np.isfinite([upper, lower]).all() or upper - lower > 1.e-7:
        raise ArithmeticError("Restricted minimax solution did not close")
    return x, z


class GroupLoss:
    """Normalize each active group by its available absolute motion."""

    def __init__(self, a, b, y, weights, penalty=0.):
        a, b = pairs(a, b)
        y, _ = vectors(y, a)
        w = np.asarray(weights, float)
        if (not len(a) or w.ndim != 2 or not len(w) or w.shape[1] != len(a)
                or not np.isfinite(w).all() or w.min() < 0 or not 0. <= penalty <= 1.):
            raise ValueError("Invalid loss groups or penalty")
        low, high = np.minimum(a, b), np.maximum(a, b)
        self.width = high - low
        self.y = np.clip(y, low, high) - a
        self.penalty = penalty
        self.delta = b - a
        mass = np.sum(w * self.width, axis=1)
        if not np.isfinite(mass).all() or not (mass > 0).any():
            raise ValueError("At least one group must have positive, finite disagreement")
        self.active = mass > 0
        self.w = np.where(self.width > 0., w[self.active], 0.) / mass[self.active, None]
        if not np.isfinite(self.w).all():
            raise ValueError("Invalid normalized weights")

    def values(self, shift):
        # Clipping the target into the allowed interval preserves loss differences.
        row = abs(shift-self.y) - abs(self.y) + self.penalty * abs(shift)
        return np.einsum("ij,j->i", self.w, row)

    def support(self, shift):
        values = self.values(shift)
        i = int(np.argmax(values))
        # On this interval the distance from a is linear.
        slope = self.w[i] * (np.sign(shift-self.y) + self.penalty * np.sign(self.delta))
        intercept = float(values[i] - np.sum(slope * shift))
        return slope, intercept, float(values[i])


def solve(a, b, y, weights, steps=4, penalty=0., family="full", tolerance=1.e-5,
          iterations=60):
    """Fit the minimax rule. The reported lower bound survives early termination.

    a is the protected empirical baseline. A group with zero disagreement
    cannot change and is omitted. If no group can move, return a unchanged.
    """
    levels = np.linspace(0., 1., count(steps)+1)
    n = count(iterations)
    if steps > 128 or n > 512 or not 0. <= tolerance < 1.:
        raise ValueError("Invalid optimization limits")
    a, b = pairs(a, b)
    bank = LinearOracle(a, b, levels, family)
    w = np.asarray(weights, float)
    if (w.ndim == 2 and len(w) and w.shape[1] == len(a) and np.isfinite(w).all()
            and w.min() >= 0. and not np.any(w[:, a != b] > 0.)):
        vectors(y, a)
        if not 0. <= penalty <= 1.:
            raise ValueError("Invalid movement penalty")
        base = Mixture(levels, bank.initial[:1], [1.])
        return Solution(base, 0., 0., 0, 1, 0, True)
    loss = GroupLoss(a, b, y, w, penalty)
    rules = list(bank.initial)
    cols = len(rules)
    x = np.empty((cols+n, len(a)))
    x[:cols] = bank.shifts
    gradient = np.empty((n+1, len(a)))
    offset = np.empty(n+1)
    matrix = np.empty((n+1, cols+n))
    gradient[0], offset[0], _ = loss.support(x[0])
    matrix[0, :cols] = np.einsum("ij,j->i", x[:cols], gradient[0]) + offset[0]
    rows = 1
    best, lower = 0., -1.
    saved = np.ones(1)
    for it in range(1, n+1):
        p, u = saddle(matrix[:rows, :cols])
        change = np.einsum("i,ij->j", p, x[:cols])
        direction, cost, score = loss.support(change)
        if score < best:
            best, saved = score, p.copy()
        grad = np.einsum("i,ij->j", u, gradient[:rows])
        atom, column, minimum = bank.search(grad)
        full_min = minimum + float(np.sum(u * offset[:rows]))
        lower = max(lower, full_min)
        if lower > best + 1.e-7:
            raise ArithmeticError("Inconsistent saddle bounds")
        if best - lower <= tolerance or it == n:
            break

        # Each added row is valid for all rules. Each new column is a
        # complete policy, so any mixture remains feasible at prediction.
        master = float(np.einsum("ij,j->i", matrix[:rows, :cols], p).max())
        restrict = score > master + 1.e-10
        price = full_min < master - 1.e-10
        if restrict:
            offset[rows], gradient[rows] = cost, direction
            matrix[rows, :cols] = np.einsum("ij,j->i", x[:cols], direction) + cost
            rows += 1
        if price and not any(np.array_equal(atom, r) for r in rules):
            rules.append(atom)
            x[cols] = column
            matrix[:rows, cols] = (np.einsum("ij,j->i", gradient[:rows], column)
                                  + offset[:rows])
            cols += 1
        elif not restrict:
            break

    use = np.flatnonzero(saved > 0.)
    model = Mixture(levels, np.asarray(rules)[use], saved[use])
    actual = float(loss.values(model.predict(a, b)-a).max())
    if not np.isfinite(actual) or abs(actual - best) > 1.e-8:
        raise ArithmeticError("Failed to reproduce deterministic mixture objective")
    return Solution(model, actual, lower, it, cols, rows, actual-lower <= tolerance)
