"""P108. Match a uniform amount of upward movement under a priority order."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import isotonic_regression

from experiments.rank_curve import fit


GRID = np.arange(33)/32.
ORDERS = ("proposal", "reverse", "relative")


def inputs(r, u, v, t):
    r, u, v = map(lambda x: np.asarray(x, float), (r, u, v))
    if (r.ndim != 1 or not len(r) or r.shape != u.shape or r.shape != v.shape or
            not np.isfinite(t) or not np.isfinite([r, u, v]).all() or
            (u < r).any() or (u > np.maximum(r, t)).any()):
        raise ValueError("Invalid protected intervals")
    return r, u, v


def score(r, u, v, t, order):
    # Smallest score has first priority.
    if order == "relative":
        return np.divide(r-u, t-r, out=np.zeros_like(r, dtype=float), where=t > r)
    if order == "reverse":
        return v
    if order != "proposal":
        raise ValueError("Unknown priority")
    return -v


def partition(stamp, mass, bins):
    """Cut only between distinct stamps. Each retained bin has positive mass."""
    if (not isinstance(bins, int) or not 1 <= bins <= 1024 or stamp.ndim != 1 or
            mass.shape != stamp.shape or not len(stamp) or not np.isfinite([stamp, mass]).all()
            or mass.min() <= 0.):
        raise ValueError("Use positive displacement mass")
    x, code = np.unique(stamp, return_inverse=True)
    cumulative = np.cumsum(np.bincount(code, weights=mass))
    if not np.isfinite(cumulative[-1]):
        raise ValueError("Overflowing displacement mass")
    idx = np.searchsorted(cumulative, cumulative[-1]*(np.arange(1, bins)/bins))
    return x[np.unique(idx[idx < len(x)-1])]


@dataclass(frozen=True)
class Table:
    threshold: float
    order: str
    ends: np.ndarray
    fractions: np.ndarray
    adaptive: int
    unrestricted: np.ndarray

    def __post_init__(self):
        k = len(self.ends)+1
        if (not np.isfinite(self.threshold) or self.order not in ORDERS or
                self.ends.ndim != 1 or not np.isfinite(self.ends).all() or
                (np.diff(self.ends) <= 0.).any() or self.fractions.shape != (len(GRID), k) or
                self.unrestricted.shape != (k,) or not isinstance(self.adaptive, int)
                or not 0 <= self.adaptive < len(GRID) or
                not np.isfinite(self.fractions).all() or not np.isfinite(self.unrestricted).all()
                or self.unrestricted.min() < 0. or self.unrestricted.max() > 1.
                or np.any(self.fractions[0] != 0.) or np.any(self.fractions[-1] != 1.)
                or (np.diff(self.fractions, axis=0) < 0.).any()):
            raise ValueError("Malformed movement table")

    def export(self):
        return dict(threshold=float(self.threshold), order=self.order, ends=self.ends.tolist(),
                    fractions=self.fractions.tolist(), adaptive=int(self.adaptive),
                    unrestricted=self.unrestricted.tolist())

    @classmethod
    def restore(cls, obj):
        return cls(obj["threshold"], obj["order"], np.asarray(obj["ends"], float),
                   np.asarray(obj["fractions"], float), obj["adaptive"],
                   np.asarray(obj["unrestricted"], float))

    def groups(self, r, u, v):
        r, u, v = inputs(r, u, v, self.threshold)
        stamp = score(r, u, v, self.threshold, self.order)
        return np.searchsorted(self.ends, stamp, side="left")

    def predict(self, r, u, v, index=16, kind="ordered"):
        """No cohort, future score, group size or outcome is used to apply a fit."""
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(GRID):
            raise ValueError("Unknown step")
        r, u, v = inputs(r, u, v, self.threshold)
        g = self.groups(r, u, v)
        if kind == "ordered":
            f = self.fractions[index, g]
        elif kind == "flat":
            f = GRID[index]
        elif kind == "halfway":
            f = .5*(self.fractions[index, g]+GRID[index])
        elif kind == "unrestricted" and index == 16:
            f = self.unrestricted[g]
        else:
            raise ValueError("Unknown decision")
        return np.clip(r+(u-r)*f, r, u)


def projection_check(curve, solution):
    """Independently reconstruct the 33 optimal values and integrate the exact area."""
    z, cdf, projected, area = curve.projection()
    # Cost of the cheapest alpha fraction is z_max*alpha minus its cumulative
    # selected mass integrated across all earlier price gaps.
    prices = np.diff(z)
    width = prices[:, None]*curve.mass[None, :]
    peak = 0.
    for values, expected in ((projected, solution.loss), (cdf, solution.flat)):
        for a, actual in zip(GRID, expected):
            cost = z[-1]*curve.total*a-np.sum(width*np.minimum(a, values[:-1]))
            peak = max(peak, abs(cost-actual))
    if not np.isfinite([area, peak]).all() or peak > 1.e-8*curve.total:
        raise ArithmeticError("Projection identity failed")
    return area, peak


def calibrate(r, u, v, y, w, t, order="proposal", bins=16, audit=True):
    """Fit a complete curve with one group priority and a 5% replacement check."""
    r, u, v = inputs(r, u, v, t)
    y, w = map(lambda z: np.asarray(z, float), (y, w))
    if (w.shape != r.shape or y.shape != r.shape or not np.isfinite([w, y]).all()
            or w.min() < 0. or not 0. < w.sum() < np.inf):
        raise ValueError("Invalid calibration sample")
    active = (u > r) & (w > 0.)
    stamp = score(r, u, v, t, order)
    if not isinstance(bins, int) or not 1 <= bins <= 1024:
        raise ValueError("Use between 1 and 1024 bins")
    if not active.any():
        table = Table(t, order, np.array([]), GRID[:, None].copy(), 32, np.array([.5]))
        return table, dict(groups=1, mass=0., area=0., error=0., selected=1., cost=0.,
                           prefix=0., movement_error=0., half_gain=0., unconstrained=0.)
    r, u, v, y, w, stamp = (z[active] for z in (r, u, v, y, w, stamp))
    ends = partition(stamp, w*(u-r), bins)
    g = np.searchsorted(ends, stamp, side="left")
    curve = fit(r, u, y, w, g)
    solution = curve.solve(GRID)
    mass = curve.total
    area, err = projection_check(curve, solution) if audit else (None, None)
    choice = solution.fraction
    # One unconstrained decision at the half budget. Retain the same groups.
    ordered = np.cumsum(curve.length)
    pieces = np.clip(.5*mass-np.r_[0., ordered[:-1]], 0., curve.length)
    relaxed = np.bincount(curve.g, weights=pieces, minlength=curve.n)
    free = np.clip(relaxed/curve.mass, 0., 1.)
    expense = float(np.sum(pieces*curve.cost))
    if (abs(np.sum(curve.mass*free)-.5*mass) > 1.e-9*mass or
            expense > solution.loss[16]+1.e-9*mass or
            abs(curve.charges((free*curve.mass)[None, :])[0]-expense) > 1.e-9*mass):
        raise ArithmeticError("Unrestricted control failed")
    cost = .95*solution.loss+.05*GRID*mass
    cost[0] = 0.
    candidates = np.flatnonzero(cost <= 0.)
    # Verify on the exact same floating-point predictions that the lookup will issue.
    for pick in candidates[::-1]:
        move = np.clip(r+choice[pick, g]*(u-r), r, u)
        direct = np.sum(w*(.95*(abs(move-y)-abs(r-y))+.05*(move-r)))
        if abs(direct-cost[pick]) > 1.e-10*max(mass, float(w.sum())):
            raise ArithmeticError("Empirical charge mismatch")
        if direct <= 0.:
            break
    if direct > 0.:
        raise ArithmeticError("No admissible decision")
    table = Table(t, order, ends, choice, int(pick), free)
    gain = solution.flat[16]-solution.loss[16]
    return table, dict(groups=curve.n, mass=mass, area=area, error=err,
                       selected=float(GRID[pick]), cost=float(direct),
                       prefix=float(solution.margin.min()), movement_error=float(solution.error.max()),
                       half_gain=float(gain), unconstrained=expense)


def ordering(table, r, u, v, y, weights):
    """Assess missing groups and displacement-weighted rank errors after prediction."""
    r, u, v = inputs(r, u, v, table.threshold)
    y, w = map(lambda x: np.asarray(x, float), (y, weights))
    if (y.shape != r.shape or w.shape != r.shape or not np.isfinite([y, w]).all()
            or w.min() < 0. or not 0. < w.sum() < np.inf):
        raise ValueError("Invalid evaluation panel")
    g = table.groups(r, u, v)
    weight = w*(u-r)
    mass = np.bincount(g, weights=weight, minlength=len(table.ends)+1)
    high = np.bincount(g, weights=weight*(y >= table.threshold), minlength=len(mass))
    nz = mass > 0.
    rate = high[nz]/mass[nz]
    projected = (isotonic_regression(rate, weights=mass[nz], increasing=False).x
                 if len(rate) else rate)
    norm = float(np.sum(mass[nz]*(rate-projected)**2))
    diff = np.diff(rate)
    dev = (table.fractions-GRID[:, None])*mass
    prefix = np.cumsum(dev, axis=1)
    extra = np.sum((table.fractions-GRID[:, None])*high, axis=1)
    return dict(groups=int(nz.sum()), available=float(mass.sum()), above=float(high.sum()),
                inversions=int((diff > 0.).sum()), worst_rise=float(diff.max(initial=0.)),
                distance=float(np.sqrt(norm/mass.sum())) if nz.any() else 0.,
                half_extra=float(extra[16]), half_total=float(dev[16].sum()),
                min_prefix=float(prefix[16].min()), min_extra=float(extra.min()),
                reversed_levels=int((extra < -1.e-12).sum()))
