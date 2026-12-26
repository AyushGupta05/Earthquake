"""P171. Recover the decision-relevant discretization of a real label.

This module works in population comparison coordinates on one fixed menu.
The strata retain the true label's side of a cutoff even beyond the actions.
Right limits of half-open intervals are represented, flagged and never treated
as actual atoms at the cutoff. See docs/menu-geometry.md for the proofs.
"""
import numpy as np


def vector(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Need a finite vector")
    return x


class Menu:
    def __init__(self, actions, cutoffs=()):
        self.x = np.unique(vector(actions))
        self.t = np.unique(vector(cutoffs))
        if not self.x.size:
            raise ValueError("Need an action")
        self.d, self.s = len(self.x), len(self.t)+1
        if not np.isfinite(self.x[-1]-self.x[0]):
            raise ValueError("Rescale the actions first")
        ends = np.clip(np.r_[-np.inf, self.t, np.inf], self.x[0], self.x[-1])
        self.rows = []
        all_knots, excluded = [], []
        self.block = []
        for j, (l, r) in enumerate(zip(ends, ends[1:])):
            knots = np.unique(np.r_[l, self.x[(self.x > l) & (self.x < r)], r])
            k = len(all_knots)
            self.rows.append(slice(k, k+len(knots)))
            self.block.extend([j]*len(knots))
            all_knots.extend(knots)
            excluded.extend([False]*len(knots))
            if l < r and j < len(self.t) and r == self.t[j]:
                excluded[-1] = True
        self.knots = np.array(all_knots)
        self.excluded = np.array(excluded)
        self.block = np.array(self.block)
        self.g = self.gain(self.knots)
        self.vertices = np.zeros((len(self.knots), self.s, self.d-1))
        self.vertices[np.arange(len(self.knots)), self.block] = self.g

    def gain(self, labels):
        """One normalized, signed absolute-error contrast per action gap."""
        y = vector(labels).clip(self.x[0], self.x[-1])
        return 2.*((y[:, None]-self.x[:-1])/np.diff(self.x)).clip(0., 1.)-1.

    def encode(self, labels):
        """One probability vector of interpolation weights per observed label."""
        y = vector(labels)
        strata = np.searchsorted(self.t, y, side="right")
        z = y.clip(self.x[0], self.x[-1])
        out = np.zeros((len(y), len(self.knots)))
        for j, rows in enumerate(self.rows):
            idx = np.flatnonzero(strata == j)
            knots = self.knots[rows]
            if len(knots) == 1:
                out[idx, rows.start] = 1.
                continue
            r = np.searchsorted(knots, z[idx]).clip(1, len(knots)-1) + rows.start
            part = (z[idx]-self.knots[r-1]) / (self.knots[r]-self.knots[r-1])
            out[idx, r-1], out[idx, r] = 1.-part, part
        return out

    def law(self, weights, closure=False):
        p = vector(weights)
        if p.shape != self.knots.shape or (p < 0.).any() or abs(p.sum()-1.) > 1.e-10:
            raise ValueError("Invalid vertex weights")
        if not closure and np.any(self.excluded & (p > 0.) & (np.roll(p, 1) == 0.)):
            raise ValueError("Excluded endpoint cannot be charged alone")
        return p

    def moments(self, weights):
        """Stratum moments. A cumulative high moment is the sum of later blocks."""
        return np.einsum("i,ijk->jk", self.law(weights, True), self.vertices)

    def identify(self, moments, masses=None, *, tol=1.e-10, closure=False):
        """Invert stratum moments. Supply stratum probabilities when necessary.

        Values within tol of zero can be ambiguous on a boundary. Use centered,
        well-scaled coordinates. Do not infer exact feasibility from rounded data.
        """
        h = np.asarray(moments, dtype=float)
        if (h.shape != (self.s, self.d-1) or not np.isfinite(h).all()
                or not 0. <= tol < 1.):
            raise ValueError("Expected one finite vector of moments per stratum")
        if masses is None:
            prob = np.full(self.s, np.nan)
            for j, rows in enumerate(self.rows):
                g = self.g[rows]
                fixed = np.flatnonzero((np.abs(g[0]) == 1.) & (g[0] == g[-1]))
                if len(fixed):
                    k = fixed[0]
                    prob[j] = h[j, k]*g[0, k]
            if np.isnan(prob).sum() > 1:
                raise ValueError("Stratum probabilities are not identified by this design")
            prob[np.isnan(prob)] = 1.-np.nansum(prob)
        else:
            prob = vector(masses)
            if prob.shape != (self.s,):
                raise ValueError("Missing stratum probabilities")
        if (prob < -tol).any() or abs(prob.sum()-1.) > tol:
            raise ValueError("Inconsistent stratum probabilities")
        p = np.empty_like(self.knots)
        for j, rows in enumerate(self.rows):
            g = self.g[rows]
            right = [prob[j]]
            for a, b in zip(g, g[1:]):
                k = np.flatnonzero(b > a)
                if len(k) != 1:
                    raise ArithmeticError("Indistinguishable knots, rescale the menu")
                i = k[0]
                right.append((h[j, i]-prob[j]*a[i])/(b[i]-a[i]))
            p[rows] = -np.diff([*right, 0.])
        if (p < -tol).any():
            raise ValueError("Negative vertex probability")
        p = np.maximum(p, 0.)
        if not np.isfinite(p).all() or p.sum() == 0.:
            raise ArithmeticError("Unstable inversion")
        p /= p.sum()
        fitted = np.bincount(self.block, weights=p, minlength=self.s)
        if (not np.allclose(self.moments(p), h, atol=tol, rtol=0.)
                or not np.allclose(fitted, prob, atol=tol, rtol=0.)):
            raise ValueError("Incompatible comparison means")
        return self.law(p, closure)

    def covariance(self, weights):
        p = self.law(weights)
        centered = (self.vertices-self.moments(p)).reshape(len(p), -1)
        return np.einsum("i,ij,ik->jk", p, centered, centered)

    def bounds(self, weights, proposed, reference):
        """Sharp lower and upper expected loss increase, per stratum, unnormalized."""
        p = self.law(weights)
        z, x = float(proposed), float(reference)
        if not self.x[0] <= z <= self.x[-1] or x not in self.x:
            raise ValueError("Need an in-range query and an existing action")
        gain = np.abs(self.knots-z)-np.abs(self.knots-x)
        hi = np.bincount(self.block, weights=p*gain, minlength=self.s)
        lo = hi.copy()
        for j, rows in enumerate(self.rows):
            knots = self.knots[rows]
            if knots[0] < z < knots[-1]:
                r = rows.start+np.searchsorted(knots, z)
                lo[j] -= 2.*min((z-self.knots[r-1])*p[r-1], (self.knots[r]-z)*p[r])
        return lo, hi

    def bet(self, weights, alternative, labels):
        """Full-budget affine test on the possible face. Infinity off the face."""
        p, q = self.law(weights), self.law(alternative, True)
        active = p > 0.
        if q[~active].any():
            raise ValueError("Alternative must lie on the null support face")
        b = self.encode(labels)
        value = np.einsum("ij,j->i", b[:, active], q[active]/p[active])
        value[b[:, ~active].any(1)] = np.inf
        return value
