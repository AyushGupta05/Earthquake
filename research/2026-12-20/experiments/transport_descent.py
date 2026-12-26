"""P262. Simultaneous absolute-loss descent with tied forecasts and uncertain membership."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from experiments.event_interval import select
from experiments.transport_fit import Design, Frontier, Point, Score, linear


MARGIN = 1.e-7


@dataclass(frozen=True)
class Block:
    pool: np.ndarray
    x: np.ndarray
    y: np.ndarray
    event: np.ndarray
    w: np.ndarray
    t: float

    def __post_init__(self):
        if (self.y.ndim != 1 or len(self.y) == 0 or self.x.ndim != 2
                or len(self.x) != len(self.y) or not self.x.shape[1]
                or any(v.shape != self.y.shape for v in (self.event, self.pool, self.w))
                or self.event.dtype.kind not in "iu" or np.any(self.w <= 0.)
                or not all(np.isfinite(v).all() for v in (self.y, self.pool, self.w, self.x, self.t))):
            raise ValueError("Expected a finite block of aligned station reports")
        _, ix, inv = np.unique(self.event, return_index=True, return_inverse=True)
        if not np.array_equal(self.y, self.y[ix][inv]):
            raise ValueError("Different targets in one event")

    def knots(self):
        return np.unique(np.r_[0., abs(self.pool-self.y), abs(self.y-self.t)])


class Part:
    """Aggregate fixed signs and sweep the remaining tied groups within each event."""
    def __init__(self, block, radius, high, separate=False, right=False):
        if not 0. <= radius < np.inf:
            raise ValueError("Invalid uncertainty radius")
        b, y, w, x = block.pool, block.y, block.w, block.x
        ev = np.arange(len(w)) if separate else block.event
        threshold = block.t
        dist = y-threshold
        possible = (dist >= -radius) if high else np.ones(len(y), bool)
        forced = (dist > radius if right else dist >= radius) if high else possible
        delta = b-y
        positive = (delta >= -radius) & ((b >= threshold) if high else True)
        movable = possible & positive & (delta <= radius)
        # Bin 0 pools all forced events. Keep optional events individually until
        # their optimal conditional subset is known. Excluded rows get weight 0.
        group = np.zeros(len(w), int)
        optional = possible & ~forced
        if optional.any():
            group[optional] = np.unique(ev[optional], return_inverse=True)[1]+1
        self.mass = np.bincount(group, weights=w*possible)
        self.required = np.arange(len(self.mass)) == 0
        factor = np.where(positive, w, -w)*possible
        self.base = np.column_stack([np.bincount(group, weights=factor*v) for v in x.T])
        ix = np.flatnonzero(movable)
        self.free = len(ix)
        if not self.free:
            return
        ix = ix[np.lexsort((b[ix], ev[ix]))]
        labels, forecasts = ev[ix], b[ix]
        start = np.r_[True, labels[1:] != labels[:-1]]
        tie = start | np.r_[False, forecasts[1:] != forecasts[:-1]]
        self.first = np.flatnonzero(tie)
        self.which = np.cumsum(tie)-1
        self.event_first = np.flatnonzero(start[tie])
        self.event_index = np.cumsum(start[tie])-1
        self.owner = group[ix[start]]
        self.variable = x[ix]*w[ix, None]

    def scan(self, beta):
        base = linear(self.base, beta)
        if not self.free:
            return base, None
        z = linear(self.variable, beta)
        sums = np.add.reduceat(z, self.first)
        before = np.r_[0., np.cumsum(sums[:-1])]
        prefix = before-before[self.event_first][self.event_index]
        partial = prefix+np.add.reduceat(np.minimum(z, 0.), self.first)
        best = np.minimum.reduceat(partial, self.event_first)
        pos = np.arange(len(partial))
        choose = np.minimum.reduceat(
            np.where(partial == best[self.event_index], pos, len(pos)), self.event_first)
        gains = -2.*np.minimum(best, 0.)
        # A nonnegative best partial sum is optimized by the initial signs.
        opt = np.where(best < 0., choose, -1)
        selected = opt[self.event_index[self.which]]
        flipped = ((self.which < selected) | ((self.which == selected) & (z < 0.)))
        extra = np.bincount(self.owner, weights=gains, minlength=len(base))
        return base+extra, flipped

    def gradient(self, keep, flipped):
        g = self.base[keep].sum(axis=0)
        if self.free:
            change = flipped & keep[self.owner][self.event_index[self.which]]
            g -= 2.*self.variable[change].sum(axis=0)
        return g


class Endpoint:
    def __init__(self, parts):
        self.parts = parts
        self.mass = np.concatenate([part.mass for part in parts])
        self.active = self.mass > 0.
        if not self.active.any():
            raise ValueError("No possible evaluation mass")
        self.forced = np.concatenate([part.required for part in parts])
        self.bounds = np.cumsum([len(part.mass) for part in parts[:-1]])

    def support(self, coef):
        values, details = zip(*(part.scan(v) for part, v in zip(self.parts, coef, strict=True)),
                              strict=True)
        score = np.concatenate(values)
        use = self.active.copy()
        use[self.active], total = select(score[self.active], self.mass[self.active],
                                         self.forced[self.active])
        mask = np.split(use, self.bounds)
        grad = np.concatenate([part.gradient(k, f)
            for part, k, f in zip(self.parts, mask, details, strict=True)])/self.mass[use].sum()
        replay = float(np.einsum("i,i->", coef.ravel(), grad))
        if abs(total-replay) > 1.e-9 or not np.isfinite([total, replay]).all():
            raise ArithmeticError("Sign sweep failed to replay")
        return replay, grad


class Directions:
    def __init__(self, blocks, radius, *, separate=False, right=False):
        if (not blocks or len({b.x.shape[1] for b in blocks}) != 1
                or len({b.t for b in blocks}) != 1):
            raise ValueError("Need comparable forecast blocks")
        if len(blocks) > 1 and not separate:
            parts = [np.unique(b.event) for b in blocks]
            if len(np.unique(np.concatenate(parts))) != sum(map(len, parts)):
                raise ValueError("Forecast blocks must use disjoint events")
        self.width = blocks[0].x.shape[1]
        self.count = len(blocks)
        self.endpoints = [Endpoint([Part(b, radius, high, separate, right) for b in blocks])
                          for high in (False, True)]
        self.bound = max(1., *(float(abs(b.x).sum(axis=1).max()) for b in blocks))

    def evaluate(self, beta):
        beta = np.asarray(beta, float)
        if beta.shape != (self.width*self.count,) or not np.isfinite(beta).all():
            raise ValueError("Incorrect direction")
        values, grad = zip(*(e.support(beta.reshape(self.count, -1)) for e in self.endpoints),
                           strict=True)
        return Score(np.array(values), np.array(grad))


@dataclass(frozen=True)
class Margin:
    direction: np.ndarray
    all_slope: float
    gain: float
    upper: float
    cuts: int
    active: int
    active_high: int
    multiplier: float

    def status(self, tol=MARGIN):
        if self.upper <= tol:
            return "bounded"
        if self.gain > tol and self.all_slope <= 1.e-12:
            return "positive"
        return "unresolved"


class Program(Frontier):
    """Directional LP for the high objective subject to weak overall improvement."""
    def __init__(self, risk, design=Design()):
        if design.dim != risk.width:
            raise ValueError("Different numbers of features")
        self.risk = risk
        a, bounds = design.domain()
        self.bounds = bounds*risk.count
        self.d = design.dim*risk.count
        self.rows = [np.r_[row, 0., 0.] for row in np.kron(np.eye(risk.count), a)]
        self.rhs = [1.]*len(self.rows)
        self.initial = len(self.rows)
        self.bound = risk.bound

    def certificate(self):
        """Solve a second LP for nonnegative weights on the generated signs."""
        planes = np.asarray(self.rows[self.initial:])
        a, high = planes[:, :self.d], -planes[:, -1]
        n = len(a)
        # For each capped simplex pay max(0, -min(g)). For each offset pay |g|.
        groups = [np.flatnonzero(x[:self.d]) for x in self.rows[:self.initial]]
        shifts = [k for k, (l, _) in enumerate(self.bounds) if l < 0.]
        count = len(groups)+len(shifts)
        rows = []
        for i, members in enumerate(groups):
            for k in members:
                row = np.r_[-a[:, k], np.zeros(count)]
                row[n+i] = -1.
                rows.append(row)
        for i, k in enumerate(shifts, start=len(groups)):
            for sign in (-1., 1.):
                row = np.r_[sign*a[:, k], np.zeros(count)]
                row[n+i] = -1.
                rows.append(row)
        # Large all-row multipliers can amplify a small reduced cost error.
        # Scale the objective as well as the rows. Recompute in magnitude units.
        sol = linprog(np.r_[np.zeros(n), np.full(count, 65536.)],
                      np.asarray(rows)*4096., np.zeros(len(rows)),
                      np.r_[high, np.zeros(count)][None, :], [1.], method="highs",
                      options={"primal_feasibility_tolerance":1.e-9,
                               "dual_feasibility_tolerance":1.e-9})
        if not sol.success:
            raise ArithmeticError(sol.message)
        lam = np.maximum(sol.x[:n], 0.)
        total = lam[high > 0.].sum()
        if not .999 < total < 1.001:
            raise ArithmeticError("Invalid mass assigned to high-label planes")
        lam /= total
        g = np.einsum("i,ij->j", lam, a)
        upper = sum(max(0., -g[ids].min()) for ids in groups)+abs(g[shifts]).sum()
        return float(upper), lam, high

    def solve(self):
        zero = np.zeros(self.d)
        self.separate(zero)
        ans = self.phase(1, 0., Point(zero, np.zeros(2), 0., 0, 0))
        upper, lam, high = self.certificate()
        value = -float(ans.values[1])
        if upper < value-1.e-8 or upper > value+MARGIN+1.e-8:
            raise ArithmeticError(f"Directional bracket mismatch {value}, {upper}")
        return Margin(ans.beta, float(ans.values[0]), value, upper, ans.cuts,
                      int((lam > 0.).sum()), int(((lam > 0.) & (high > 0.)).sum()),
                      float(lam[high == 0.].sum()))


def critical(block, design=Design(), *, separate=False, tol=MARGIN):
    """Binary search first sign configuration with margin at or below tol."""
    knots = block.knots()
    checks = {}
    def get(j):
        if j not in checks:
            risk = Directions([block], knots[j//2], separate=separate, right=(j % 2 == 1))
            checks[j] = Program(risk, design).solve()
        return checks[j].status(tol)
    low, high = -1, 2*len(knots)-2
    if get(high) != "bounded":
        raise ArithmeticError("No upper certificate at enclosing radius")
    while low+1 < high:
        j = (low+high)//2
        s = get(j)
        if s == "positive":
            low = j
        elif s == "bounded":
            high = j
        else:
            # Keep the bracket when the requested threshold is numerically unresolved.
            break
    return dict(left=0. if low == -1 else float(knots[low//2]), right=float(knots[high//2]),
                left_open=low >= 0 and bool(low % 2), right_open=bool(high % 2),
                positive_gain=0. if low == -1 else checks[low].gain,
                upper_bound=checks[high].upper, index=high, exact_index=high == low+1,
                tests=len(checks), knots=len(knots))
