"""P264. Fit a sequence-robust correction with central probability constraints."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.radial import Population
from experiments.transport_fit import FEAS, GAP, Frontier, Point, Score, linear


@dataclass(frozen=True)
class Design:
    anchor: str = "quarter"
    names: tuple = ("pool", "ordinary", "high", "mix")
    gated: bool = True

    def __post_init__(self):
        valid = {"mix", "pool", "ordinary", "high", "quarter", "prior"}
        if (not self.names or self.anchor in self.names or self.anchor not in valid
                or not set(self.names) <= valid or len(self.names) != len(set(self.names))):
            raise ValueError("Invalid forecast bank")

    @property
    def dim(self):
        return len(self.names)*(1+int(self.gated))

    def domain(self):
        return np.kron(np.eye(1+int(self.gated)), np.ones((1, len(self.names)))), [(0., 1.)]*self.dim

    def inputs(self, reports, t):
        p, b = [np.asarray(reports[k], float) for k in ("pool", self.anchor)]
        a = [np.asarray(reports[k], float) for k in self.names]
        if (p.ndim != 1 or len(p) < 1 or not np.isfinite(t)
                or any(v.shape != p.shape or not np.isfinite(v).all() for v in (p, b, *a))):
            raise ValueError("Expected one estimate of every type on every recording")
        x = np.column_stack([v-b for v in a])
        if self.gated:
            g = np.clip(p-t+2., 0., 1.)[:, None]
            x = np.column_stack(((1.-g)*x, g*x))
        return b, x

    def apply(self, reports, t, beta):
        beta = np.asarray(beta, float)
        if (beta.shape != (self.dim,) or not np.isfinite(beta).all() or np.any(beta < 0.)
                or np.max(linear(self.domain()[0], beta)) > 1.+1.e-12):
            raise ValueError("Weights outside the convex hull")
        b, x = self.inputs(reports, t)
        return b+linear(x, beta)


@dataclass(frozen=True)
class Task:
    design: Design = Design()
    use: str = "low"
    uncertainty: str = "radial"
    gamma: float = 1.25
    separate: bool = False

    def __post_init__(self):
        if (self.use not in ("low", "all") or self.uncertainty not in ("radial", "hard", "nominal")
                or not 1. <= self.gamma < np.inf):
            raise ValueError("Invalid uncertainty or protection")


PRIMARY = "P264"
TASKS = {
    PRIMARY: Task(),
    "P264_nominal": Task(uncertainty="nominal"),
    "P264_hard": Task(uncertainty="hard"),
    "P264_separate": Task(separate=True),
    "P264_equal": Task(gamma=1.),
    "P264_all": Task(use="all"),
    "P264_constant": Task(Design(gated=False)),
    "P264_direct": Task(Design(names=("high",), gated=False)),
    "P264_pool": Task(Design("pool", ("quarter", "ordinary", "high", "mix"))),
    "P264_prior": Task(Design("prior")),
}


class Risk:
    def __init__(self, task, cal, y, event, group, w, t, grid):
        if grid not in (0., 10., 100., 1000.):
            raise ValueError("Unexpected calibration grid")
        self.radius = .5/grid if grid and task.uncertainty != "nominal" else 0.
        self.b, self.x = task.design.inputs(cal, t)
        self.pop = Population(self.b, y, event, group, w, t, self.radius, gamma=task.gamma,
                              hard=task.uncertainty == "hard", separate=task.separate)
        self.kinds = [task.use, "high"]
        self.possible = all(self.pop.worst(self.b, kind) is not None for kind in self.kinds)
        self.replay = self.residual = 0.
        self.rounds = 0

    def evaluate(self, beta):
        if not self.possible:
            raise ValueError("Unboundedly small class mass")
        a = self.b+linear(self.x, beta)
        regions = [self.pop.worst(a, k) for k in self.kinds]
        self.replay = max(self.replay, *(v.replay for v in regions))
        self.residual = max(self.residual, *(v.residual for v in regions))
        self.rounds = max(self.rounds, *(v.iterations for v in regions))
        z = np.array([v.value for v in regions])
        grad = np.array([np.einsum("i,ij->j", v.gradient, self.x) for v in regions])
        return Score(z, grad)


def project(problem, zero, limit=384):
    """Minimize the conditional high excess. The starting decision is feasible."""
    problem.separate(zero)
    lower, beta, values = -problem.bound, zero, np.zeros(2)
    for it in range(1, limit+1):
        x, bound = problem.master(1, 0.)
        lower = max(lower, bound)
        trial = problem.separate(x)
        # A binding constraint can miss zero by the LP tolerance. Shrink
        # only when the high value is already within the objective budget.
        # Convexity bounds the cost of removing a fraction f by f*|high|.
        if trial[0] > 0. and trial[1] < 0. and trial[1]-lower < .95*GAP:
            fraction = min(1., .75*max(0., GAP+lower-trial[1])/(-trial[1]))
            short = (1.-fraction)*x
            z = problem.separate(short)
            if z[0] <= 1.e-13 and (trial[0] > 1.e-13 or z[0] <= 0.):
                trial, x = z, short
        if trial[0] <= 1.e-13 and trial[1] < values[1]:
            values, beta = trial, x
        if values[1]-lower <= GAP:
            if values[1] < lower-GAP:
                raise ArithmeticError("Radial lower bound exceeds the attained value")
            return Point(beta, values, float(lower), it, len(problem.rows)-problem.initial)
    raise ArithmeticError(f"Radial optimum unresolved: {values}, {lower}, {trial}")


def fit(task, cal, y, event, group, w, t, grid):
    risk = Risk(task, cal, y, event, group, w, t, grid)
    zero = np.zeros(task.design.dim)
    meta = dict(anchor=task.design.anchor, size=len(zero), protection=task.use,
                uncertainty=task.uncertainty, radius=risk.radius, gamma=task.gamma,
                separate=task.separate, empty=not risk.possible)
    if not risk.possible:
        return zero, dict(**meta, fallback=True, iterations=0, cuts=0)
    problem = Frontier(risk, task.design)
    opt = project(problem, zero)
    # Identity is optimal within tolerance if the *lower bound* already
    # rules out any high gain greater than GAP.
    use_anchor = opt.lower >= -GAP
    beta = zero if use_anchor else opt.beta
    actual = risk.evaluate(beta).values
    error = actual[1]-opt.lower
    if (abs(error) > GAP+1.e-12 or actual.max() > FEAS
            or not np.isfinite(actual).all() or not np.isfinite(error)):
        raise ArithmeticError("Unverified radial solution")
    return beta, dict(**meta, fallback=use_anchor, iterations=opt.iterations, cuts=opt.cuts,
                      constrained=actual[0], high=actual[1], lower=opt.lower, gap=error,
                      replay=risk.replay, residual=risk.residual, rounds=risk.rounds)
