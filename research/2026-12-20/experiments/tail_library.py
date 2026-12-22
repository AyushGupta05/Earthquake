"""P253. Exact transcript bounds for optimized bounded-loss libraries (small LPs)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from experiments.paired_shortfall import Tail
from experiments.tail_edges import Grid


def _features(x):
    return np.column_stack((np.ones(len(x)), x))


def _linear(design, planes):
    return np.einsum("ik,jk->ij", design, planes)


def _solve(cost, a, b, bounds, eq=None):
    match = {} if eq is None else {"A_eq":eq[None, :-1], "b_eq":eq[-1:]}
    lp = linprog(cost, A_ub=a, b_ub=b, bounds=bounds, method="highs",
                 options={"primal_feasibility_tolerance":1.e-9,
                          "dual_feasibility_tolerance":1.e-9}, **match)
    if lp.status == 2:
        raise ValueError("No compatible shortfall library")
    if not lp.success:
        raise ArithmeticError(lp.message)
    return lp.x


@dataclass(frozen=True)
class Witness:
    points: np.ndarray  # a row [z, g1, ..., gm] per reference action
    maximum: float
    height: float

    def values(self, x):
        return np.minimum(self.height, np.min(_linear(_features(x), self.points), axis=1))

    def laws(self):
        """Construct the probability laws, including constants, rather than just planes."""
        for row in self.points:
            z = row[0]
            h = self.height
            result = []
            for g in row[1:]:
                if z == h:
                    result.append(Tail.fit([h], [1.]))
                else:
                    result.append(Tail.fit([h, z], [g, max(0., h-z-g)]))
            yield result


def transcript(exact: Grid, x, v, height):
    """Min and max possible signed regret and pointers to attaining libraries.

    Use the complete zero-tolerance grid. The query locations may be elsewhere
    in the scenario domain, including points in the relative interior.
    """
    h = float(height)
    y, t = np.asarray(x, float), np.asarray(v, float)
    m = exact.points.shape[1]
    if (exact.gap or not np.isfinite(h) or h <= 0. or t.ndim != 1 or y.shape != (len(t), m)
            or not np.isfinite(y).all() or not np.isfinite(t).all() or np.any(y < 0.)
            or np.any(y.sum(axis=1) < 1.-1.e-12) or np.any(t < 0.) or np.any(t > h)
            or np.any(exact.loss > h+1.e-10*h)):
        raise ValueError("Need an exact grid, bounded losses and valid queries")
    # Normalize loss units. The last coordinate of the lower problem is
    # the maximum of candidate minus one touching plane over the exact grid.
    e, q = _features(exact.points), _features(y)
    f, t = exact.loss/h, t/h
    a = np.vstack((_features(np.eye(m)), -q))
    b = np.r_[np.ones(m), -t]
    lower_a = np.block([[a, np.zeros((len(a), 1))], [-e, -np.ones((len(e), 1))]])
    lower_b = np.r_[b, -f]
    box = [(0., 1.)]*(m+1)
    touch = []
    low = float(np.max(f-1.))
    for row, val in zip(q, t, strict=True):
        solution = _solve(np.r_[np.zeros(m+1), 1.], lower_a, lower_b, box+[(None, None)],
                          eq=np.r_[row, 0., val])
        low = max(low, solution[-1])
        touch.append(solution[:-1])
    high, chosen = -np.inf, None
    for row, val in zip(e, f, strict=True):
        k = _solve(row, a, b, box)
        diff = float(val-np.dot(row, k))
        if diff > high:
            high, chosen = diff, k
    base = np.vstack([np.r_[1., np.zeros(m)], *touch])

    def certify(rows, target):
        clean = np.clip(rows.copy(), 0., 1.)
        clean[:, 1:] = np.minimum(clean[:, 1:], 1.-clean[:, :1])
        witness = Witness(h*clean, float(h*target), h)
        pred = witness.values(y)
        supremum = np.max(exact.loss-witness.values(exact.points))
        if (np.max(abs(pred/h-t), initial=0.) > 2.e-7
                or abs(supremum/h-target) > 2.e-7):
            raise ArithmeticError("Certificate misses a query or regret")
        return witness
    return certify(base, low), certify(np.vstack([base, chosen]), high)
