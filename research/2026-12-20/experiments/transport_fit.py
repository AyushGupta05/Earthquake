"""P261. Fit paired all-label and moving-tail forecasts with a common event target."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from experiments.event_interval import Curves


ALL = ("mix", "ordinary", "high", "quarter", "prior")
GAP = 1.e-7
FEAS = 1.e-8


@dataclass(frozen=True)
class Design:
    names: tuple = ALL
    gated: bool = True
    bias: bool = True

    def __post_init__(self):
        if ((not self.names and not self.bias) or not set(self.names) <= set(ALL)
                or len(set(self.names)) != len(self.names)):
            raise ValueError("Specify a nonempty forecast design")

    @property
    def dim(self):
        return (len(self.names)+int(self.bias))*(1+int(self.gated))

    def columns(self, points, threshold, scale):
        p = np.asarray(points["pool"], float)
        if (p.ndim != 1 or not len(p) or not np.isfinite(p).all()
                or not 0. < scale < np.inf or not np.isfinite(threshold)):
            raise ValueError("Invalid pooled reports or forecast scales")
        cols = []
        for k in self.names:
            v = np.asarray(points[k], float)
            if v.shape != p.shape or not np.isfinite(v).all():
                raise ValueError("Incompatible report")
            cols.append(v-p)
        if self.bias:
            cols.append(np.full_like(p, .25*scale))
        x = np.column_stack(cols)
        if self.gated:
            g = np.clip(p-threshold+2., 0., 1.)[:, None]
            x = np.column_stack(((1.-g)*x, g*x))
        return x

    def domain(self):
        """Rows of the simplex constraints and bounds. Unused mass stays on the pool."""
        groups = 1+int(self.gated)
        size = len(self.names)
        width = size+int(self.bias)
        a = np.zeros((groups if size else 0, self.dim))
        for j in range(len(a)):
            a[j, j*width:j*width+size] = 1.
        bounds = ([(0., 1.)]*size+([(-1., 1.)] if self.bias else []))*groups
        return a, bounds


@dataclass(frozen=True)
class Task:
    design: Design = Design()
    mode: str = "shared"

    def __post_init__(self):
        if self.mode not in ("shared", "separate", "fixed", "nominal"):
            raise ValueError("Unknown target uncertainty")


PRIMARY = "P261"
TASKS = {
    PRIMARY: Task(),
    "P261_separate": Task(mode="separate"),
    "P261_fixed": Task(mode="fixed"),
    "P261_nominal": Task(mode="nominal"),
    "P261_constant": Task(Design(gated=False)),
    "P261_no_offset": Task(Design(bias=False)),
    "P261_offset": Task(Design((), False, True)),
    "P261_offset_nominal": Task(Design((), False, True), "nominal"),
    "P261_simple": Task(Design(ALL[:3])),
}
FIRST = "P261_first"


def linear(x, v):
    return np.einsum("ij,j->i", x, v)


@dataclass(frozen=True)
class Score:
    values: np.ndarray
    slopes: np.ndarray


class Risk:
    """Separation oracle for comparative risk over all rows and high labels."""
    def __init__(self, pool, features, y, event, w, threshold, radius, mode):
        y, w, pool, x = (np.asarray(v, float) for v in (y, w, pool, features))
        event = np.asarray(event)
        if (y.ndim != 1 or not len(y) or x.ndim != 2 or x.shape[0] != len(y)
                or x.shape[1] == 0 or any(z.shape != y.shape for z in (pool, event, w))
                or np.any(w <= 0.) or event.dtype.kind not in "iu"
                or not np.isfinite([pool, y, w]).all() or not np.isfinite(x).all()
                or not np.isfinite(threshold) or not 0. <= radius < np.inf
                or mode not in ("shared", "separate", "fixed", "nominal")):
            raise ValueError("Invalid comparative calibration problem")
        _, ix, inv = np.unique(event, return_index=True, return_inverse=True)
        if not np.array_equal(y, y[ix][inv]):
            raise ValueError("Each event must have one training label")
        self.y, self.x, self.p, self.t = y, x, pool, threshold
        self.radius = 0. if mode == "nominal" else radius
        self.event = np.arange(len(y)) if mode == "separate" else event
        self.mode = "fixed" if mode == "fixed" else "moving"
        self.nominal = y >= threshold
        self.possible = self.nominal.any() if self.mode == "fixed" else (
            y-threshold >= -self.radius).any()
        self.w = w/w.sum()
        if np.any(self.w <= 0.) or not np.isfinite(self.w).all():
            raise ArithmeticError("Invalid normalized weights")

    def evaluate(self, beta):
        if (np.shape(beta) != (self.x.shape[1],) or not np.isfinite(beta).all()
                or not self.possible):
            raise ValueError("Invalid coefficients or empty evaluation class")
        a = self.p+linear(self.x, beta)
        z = None
        if self.radius > 0.:
            z = Curves(a, self.p, self.y, self.event, self.t, self.w)
        value, planes = [], []
        for j, kind in enumerate(("all", self.mode)):
            if z is None:
                labels = self.y
                total = self.w if j == 0 else self.w*self.nominal
            else:
                outcome = z.worst(self.radius, kind)
                labels = outcome.labels[z.inv]
                total = self.w*outcome.included[z.inv]
            prob = total/total.sum()
            delta = float(np.einsum("i,i->", prob, abs(a-labels)-abs(self.p-labels)))
            if z is not None and abs(delta-outcome.delta) > 1.e-9:
                raise ArithmeticError("Inconsistent worst common-label excess")
            value.append(delta)
            planes.append(np.einsum("i,ij->j", prob*np.sign(a-labels), self.x))
        return Score(np.asarray(value), np.asarray(planes))


@dataclass(frozen=True)
class Point:
    beta: np.ndarray
    values: np.ndarray
    lower: float
    iterations: int
    cuts: int


class Frontier:
    """LP outer approximation of both epigraphs. The identity is always attainable."""
    def __init__(self, risk, design):
        if design.dim != risk.x.shape[1]:
            raise ValueError("Mismatched design and risk")
        simplex, self.bounds = design.domain()
        self.risk = risk
        self.d = design.dim
        self.rows = [np.r_[v, 0., 0.] for v in simplex]
        self.rhs = [1.]*len(simplex)
        self.initial = len(self.rows)
        # Both loss differences are bounded by the largest movement of any row.
        self.bound = max(1.e-6, float(np.max(np.sum(abs(risk.x), axis=1))))

    def separate(self, beta):
        score = self.risk.evaluate(beta)
        for j, slope in enumerate(score.slopes):
            plane = np.zeros(self.d+2)
            plane[:self.d] = slope
            plane[self.d+j] = -1.
            intercept = float(np.einsum("i,i->", slope, beta)-score.values[j])
            if intercept < -1.e-9 or not np.isfinite(intercept):
                raise ArithmeticError("Invalid supporting plane at the pool")
            self.rows.append(plane)
            self.rhs.append(max(0., intercept))
        return score.values

    def master(self, index, cap):
        """Relax epigraphs with known planes. Reprice the dual over the exact design."""
        mat = np.asarray(self.rows)
        a, b = mat[:, :self.d], np.asarray(self.rhs)
        target = -mat[:, self.d+index]
        constrained = -mat[:, self.d+1-index]
        rhs = b+constrained*cap
        # Express the losses in smaller units. A steep frontier can amplify even
        # a tiny tolerance on the constrained axis into a material objective gap.
        scale = 4096.
        master = np.column_stack((scale*a, -target))
        master[:self.initial] /= scale
        top = scale*rhs
        top[:self.initial] /= scale
        opts = {"primal_feasibility_tolerance":1.e-9, "dual_feasibility_tolerance":1.e-9}
        lp = linprog(np.r_[np.zeros(self.d), 1.], master, top,
                     bounds=[*self.bounds, (None, None)], method="highs", options=opts)
        if not lp.success:
            raise ArithmeticError(f"Transport LP failed: {lp.message}")
        weights = np.maximum(-lp.ineqlin.marginals, 0.)
        weights[:self.initial] = 0.
        mass = weights[target > 0.].sum()
        if not .99 < mass < 1.01:
            raise ArithmeticError("Inconsistent dual objective mass")
        weights /= mass
        # Use only nonnegative cut weights. For a feasible coefficient vector
        # the weighted constraints contribute at most zero, so their addition
        # gives a valid lower bound. Minimize that affine minorant analytically.
        g = np.einsum("i,ij->j", weights, a)
        lower = -float(np.einsum("i,i->", weights, rhs))
        beta = lp.x[:self.d].copy()
        for row in a[:self.initial]:
            use = row > 0.
            lower += min(0., g[use].min())
            beta[use] = np.maximum(beta[use], 0.)
            beta[use] /= max(1., beta[use].sum())
        for k, (left, right) in enumerate(self.bounds):
            if left < 0.:
                lower -= abs(g[k])
                beta[k] = np.clip(beta[k], left, right)
        if not np.isfinite(lower) or lower > lp.fun/scale+GAP:
            raise ArithmeticError("Inconsistent transport relaxation")
        return beta, lower

    def phase(self, index, cap, initial, limit=384):
        if index not in (0, 1) or not -self.bound <= cap <= 0.:
            raise ValueError("Invalid epigraph constraint")
        other = 1-index
        beta, values = initial.beta.copy(), initial.values.copy()
        if values[other] > cap+FEAS or values[index] > FEAS:
            raise ValueError("Expected a feasible initial point")
        lower = -self.bound
        for it in range(1, limit+1):
            current, bound = self.master(index, cap)
            lower = max(lower, bound)
            score = self.separate(current)
            if score[other] > cap and initial.values[other] < cap and score[index] < values[index]:
                # Restore feasibility by convex interpolation with a strictly
                # feasible incumbent. Re-evaluate the actual worst case.
                excess = score[other]-cap
                share = excess/(score[other]-initial.values[other])
                current = (1.-share)*current+share*initial.beta
                score = self.separate(current)
            if score[other] <= cap+1.e-13 and score[index] < values[index]:
                beta, values = current.copy(), score.copy()
            if values[index]-lower <= GAP:
                if values[index] < lower-GAP:
                    raise ArithmeticError("Bound inversion in transport projection")
                return Point(beta, values, float(lower), it, len(self.rows)-self.initial)
        raise ArithmeticError(f"Unresolved transport optimum, phase {index}, {values}, {lower}")

    def solve(self):
        zero = np.zeros(self.d)
        start = Point(zero, np.zeros(2), 0., 0, 0)
        if not self.risk.possible:
            return start, start
        self.separate(zero)
        first = self.phase(0, 0., start)
        second = self.phase(1, first.values[0]/2., first)
        return first, second


def fit(task, reports, y, event, w, threshold, grid):
    if grid not in (0., 10., 100., 1000.):
        raise ValueError("Unexpected calibration grid")
    scale = max(.0001, float(np.average(abs(reports["pool"]-y), weights=w)))
    radius = .5/grid if grid else 0.
    x = task.design.columns(reports, threshold, scale)
    risk = Risk(reports["pool"], x, y, event, w, threshold, radius, task.mode)
    return scale, Frontier(risk, task.design).solve()


def predict(task, points, threshold, scale, beta):
    x = task.design.columns(points, threshold, scale)
    mat, bounds = task.design.domain()
    if (np.shape(beta) != (x.shape[1],) or not np.isfinite(beta).all()
            or np.any(linear(mat, beta) > 1.+FEAS)
            or any(v < lo-FEAS or v > hi+FEAS for v, (lo, hi) in zip(beta, bounds, strict=True))):
        raise ValueError("Inadmissible forecast coefficients")
    return points["pool"]+linear(x, beta)
