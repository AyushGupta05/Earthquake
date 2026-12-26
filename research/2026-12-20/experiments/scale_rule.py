"""P94. The greatest upward correction with separate error checks by interval."""
from dataclasses import dataclass

import numpy as np


def _geometry(knots, cap, lipschitz, contamination):
    t = np.array(knots, dtype=float, copy=True)
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or (np.diff(t) <= 0.).any()
            or not np.isfinite([cap, lipschitz, contamination]).all() or cap <= 0.
            or lipschitz < 1. or not 0. <= contamination < .5):
        raise ValueError("Expected increasing knots, D > 0, K >= 1 and contamination in [0, .5)")
    slope = (1.-1./lipschitz)/cap
    if not np.isfinite(slope) or slope*cap >= 1. or not np.isfinite(slope*np.diff(t)).all():
        raise ValueError("Numerically singular geometry")
    return t, slope


def _inputs(r, u, knots, cap, slope):
    r, u = np.asarray(r, float), np.asarray(u, float)
    if (r.ndim != 1 or r.shape != u.shape or not len(r) or not np.isfinite([r, u]).all()
            or (r < knots[0]).any() or (u > knots[-1]).any() or (u < r).any()
            or (u-r > cap + 8*np.finfo(float).eps*np.maximum(1., abs(u))).any()
            or (slope*(u-r) >= 1.).any()):
        raise ValueError("Check the paired endpoints, their range and their maximum difference")
    return r, u


@dataclass(frozen=True)
class Scale:
    knots: np.ndarray
    offsets: np.ndarray
    cap: float
    lipschitz: float
    contamination: float

    def __post_init__(self):
        t, s = _geometry(self.knots, self.cap, self.lipschitz, self.contamination)
        b = np.array(self.offsets, float, copy=True)
        step = s*np.diff(t)
        if (b.shape != step.shape or not np.isfinite(b).all() or (b > 1.).any()
                or (b < -step).any() or (b[1:] > (b+step)[:-1]).any()):
            raise ValueError("Incompatible offsets or upward jump between intervals")
        for key, val in (("knots", t), ("offsets", b)):
            val.setflags(write=False)
            object.__setattr__(self, key, val)

    @property
    def slope(self):
        return (1.-1./self.lipschitz)/self.cap

    def export(self):
        return dict(protocol=94, knots=self.knots.tolist(), offsets=self.offsets.tolist(),
                    cap=float(self.cap), lipschitz=float(self.lipschitz),
                    contamination=float(self.contamination))

    @classmethod
    def restore(cls, cfg):
        if cfg["protocol"] != 94:
            raise ValueError("Wrong scale profile version")
        return cls(*(cfg[k] for k in ("knots", "offsets", "cap", "lipschitz", "contamination")))

    def fraction(self, z):
        z = np.asarray(z, float)
        if not np.isfinite(z).all():
            raise ValueError("A finite threshold is required")
        j = np.searchsorted(self.knots[1:], z, side="left").clip(0, len(self.offsets)-1)
        val = np.clip(self.offsets[j]+self.slope*(z-self.knots[j]), 0., 1.)
        return np.where(z <= self.knots[0], 1., np.where(z > self.knots[-1], 0., val))

    def predict(self, r, u):
        """Binary search over the right limits attained from inside each cell."""
        s = self.slope
        r, u = _inputs(r, u, self.knots, self.cap, s)
        d = u-r
        right = self.knots[1:]
        end = (self.offsets+s*np.diff(self.knots)).clip(0., 1.)
        lo = np.zeros(len(r), dtype=np.int64)
        hi = np.full(len(r), len(right), dtype=np.int64)
        # Locate the first right endpoint that is strictly above the report.
        for _ in range(len(right).bit_length()):
            mid = (lo+hi)//2
            j = np.minimum(mid, len(right)-1)
            reached = r+d*end[j] >= right[j]
            lo = np.where((lo < hi) & reached, mid+1, lo)
            hi = np.where(~reached, mid, hi)
        j = np.minimum(lo, len(right)-1)
        l = self.knots[j]
        point = r + d*((self.offsets[j]+s*(r-l))/(1.-s*d))
        return np.clip(np.clip(point, l, right[j]), r, u)


def last_offset(start, rate, width, target, w, limit, eps):
    """Solve a single nonempty cell. The feasible set need not be connected."""
    factor = 2.*(1.-eps)
    total = np.sum(w*width)

    def cost(b):
        move = np.clip(rate*(b-start), 0., width)
        return float(np.sum(w*(move-factor*np.minimum(move, target))))

    if cost(limit) <= 0.:
        return float(limit)
    # Every hinge before 'limit' is a possible turn. Equal coordinates
    # contribute together, including the zero-target and full-target cases.
    points = np.concatenate([start, start+target/rate, start+width/rate, [limit]])
    size = w*rate
    step = np.concatenate([(1.-factor)*size, factor*size, -size, [0.]])
    order = np.argsort(points, kind="stable")
    points, step = points[order], step[order]
    first = np.r_[0, np.flatnonzero(np.diff(points) > 0.)+1]
    knots = points[first]
    stop = np.searchsorted(knots, limit, side="right")
    knots = knots[:stop]
    slopes = np.cumsum(np.add.reduceat(step, first)[:stop])
    values = np.r_[0., np.cumsum(np.diff(knots)*slopes[:-1])]
    # Check the last approximately feasible vertex with the original
    # clipped formula. Interpolate once on the final affine segment.
    slack = 1.e-12*total
    for j in np.flatnonzero(values <= slack)[::-1]:
        left = knots[j]
        low = cost(left)
        if low > slack:
            continue
        if j+1 == len(knots) or low >= 0.:
            return float(left)
        right = knots[j+1]
        high = cost(right)
        if high <= 0.:
            raise ArithmeticError("Inconsistent slope accumulation")
        return float(np.clip(left+(right-left)*(-low/(high-low)), left, right))
    raise ArithmeticError("Lost the zero-movement option")


def fit(r, u, y, w, knots, cap, lipschitz=2., contamination=0.):
    """Greatest calibrated ramp profile. Inputs to the live rule are only r and u."""
    t, s = _geometry(knots, cap, lipschitz, contamination)
    r, u = _inputs(r, u, t, cap, s)
    y, w = np.asarray(y, float), np.asarray(w, float)
    if (y.shape != r.shape or w.shape != r.shape or not np.isfinite([y, w]).all()
            or w.min() < 0. or not 0. < w.sum() < np.inf):
        raise ValueError("Aligned labels and nonnegative weights with positive mass required")
    b, rows, limit = [], [], 1.
    eps = contamination
    for l, h in zip(t[:-1], t[1:]):
        ix = (r < h) & (u > l) & (u > r) & (w > 0.)
        x = r[ix]
        d = u[ix]-x
        low, high = np.maximum(l, x), np.minimum(h, u[ix])
        width = high-low
        rate = d/(1.-s*d)
        start = (low-x)/d-s*(low-l)
        target = np.clip(y[ix]-low, 0., width)
        mass = w[ix]
        offset = last_offset(start, rate, width, target, mass, limit, eps) if len(x) else limit
        offset = float(np.clip(offset, -s*(h-l), limit))
        b.append(offset)
        move = np.clip(rate*(offset-start), 0., width)
        loss = move-2.*np.minimum(move, target)
        available = float(np.sum(mass*width))
        used = float(np.sum(mass*move))
        change = float(np.sum(mass*loss))
        bound = (1.-eps)*change+eps*used
        if not np.isfinite([bound, available]).all() or bound > 2.e-11*available:
            raise ArithmeticError("Selected an infeasible offset")
        rows.append(dict(left=l, right=h, n=len(x), eligible=available, moved=used,
                         change=change, worst=bound, limit=limit, offset=offset))
        limit = float(np.clip(offset+s*(h-l), 0., 1.))
    return Scale(t, b, cap, lipschitz, eps), rows
