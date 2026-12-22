"""P224. One aggregate for every price, with a feasible lower certificate."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from experiments.path_validation import distribution, sweep
from experiments.universal_path import geometry
from experiments.universal_rank import costs, fit


def simplex(v):
    z = np.maximum(v, 0.)
    s = np.sum(z)
    if not np.isfinite(s) or s <= 0.:
        raise ArithmeticError("Invalid mixture returned")
    return z/s


def pool(d, bands, models, weights):
    """Barycenter within each class. Preserve the same window masses."""
    if len(models) != len(weights):
        raise ValueError("Incompatible mixture")
    a = simplex(weights)
    atoms = []
    for j, q in enumerate(d.knots):
        z = np.einsum("m,mih->ih", a, np.stack([y.atoms[j] for y in models]))
        atoms.append(np.maximum.accumulate(z, axis=1).clip(q[:, :1], q[:, -1:]))
    return distribution(d, bands, atoms)


class Objective:
    def __init__(self, d, bands, models):
        if len(bands) != 2 or d.classes != 2 or not models:
            raise ValueError("Require a two-class problem with candidates")
        self.d = d
        self.bands = bands
        self.models = models
        for model in models:
            if (not np.array_equal(model.key, d.key)
                    or not np.array_equal(model.probs, d.probabilities)
                    or len(model.weights) != 2 or len(model.atoms) != 2):
                raise ValueError("Different class probabilities")
            for j, (x, band, q) in enumerate(zip(model.atoms, bands, d.knots)):
                w = band.intervals()[0]
                if (not np.array_equal(w, model.weights[j])
                        or x.shape != (len(q), len(w)) or not np.isfinite(x).all()
                        or (np.diff(x, axis=1) < 0.).any() or (x < q[:, :1]).any()
                        or (x > q[:, -1:]).any()):
                    raise ValueError("Incompatible ordered atoms")
        self.m = len(models)

    def evaluate(self, alpha):
        return self.active(pool(self.d, self.bands, self.models, alpha))

    def active(self, dist):
        raise NotImplementedError


class Regret(Objective):
    """Separation for actual validation regret, with one global price sweep."""
    def __init__(self, d, bands, models):
        super().__init__(d, bands, models)
        self.truth = sweep(d, bands, fit(d, bands).issue(d))
        _, self.critical, _, _ = geometry(models[0])
        self.z = np.stack([np.column_stack(m.atoms) for m in models])
        t = self.truth.breaks/(1.+self.truth.breaks)
        self.endpoints = np.stack([np.r_[.5, t], np.r_[t, 1.]])

    def active(self, dist):
        d = self.d
        curve = sweep(d, self.bands, dist)
        gap = self.truth.gains-curve.gains
        delta = (1.-self.endpoints)*gap[:, 0]+self.endpoints*gap[:, 1]
        side, i = np.unravel_index(np.argmax(delta), delta.shape)
        t = self.endpoints[side, i]
        # Segment i starts immediately after the i-th break, or at the
        # lower median of the equal price. Access by index to avoid
        # reversing the normalized price transform near ties.
        k = ((self.critical <= curve.breaks[i-1]) if i else (self.critical < 1.)).sum(1)
        rows = np.arange(len(k))
        base = self.z[:, rows, k]
        x = np.column_stack(dist.atoms)[rows, k]
        slope = np.zeros(len(x))
        for c, (price, q, band) in enumerate(zip((1.-t, t), d.knots, self.bands)):
            mass = d.mass[:, c]
            g = np.einsum("i,ij->j", mass, abs(d.anchor[:, None]-q)-abs(x[:, None]-q))
            for w, l, r in zip(*band.intervals()):
                jj = l+np.argmin(g[l:r+1])
                slope += price*w*mass*np.sign(x-q[:, jj])
        return float(delta[side, i]), np.einsum("i,mi->m", slope, base-x)


class Discrepancy(Objective):
    """Separation for the price-uniform upper bound of P221."""
    def __init__(self, d, bands, models):
        super().__init__(d, bands, models)
        self.order = np.argsort(d.key, kind="stable")
        s = d.key[self.order]
        self.starts = np.r_[0, 1+np.flatnonzero(s[1:] != s[:-1])]
        self.block = np.searchsorted(s[self.starts], d.key)
        self.terms = []
        for j, ((q, a, b), band) in enumerate(zip(d.views(0.), bands)):
            h = costs(self.order, self.starts, q, a, b)
            fixed = np.einsum("i,ij->j", b, abs(q-a[:, None]))
            windows = tuple(zip(*band.intervals()))
            ceilings = np.column_stack([2.*h[:, l:r+1].min(1) for _, l, r in windows])
            base = np.stack([m.atoms[j] for m in models])
            self.terms.append((q, a, b, windows, ceilings, fixed, base))

    def active(self, dist):
        errors, slopes = [], []
        for atom, args in zip(dist.atoms, self.terms):
            q, a, b, windows, ceilings, fixed, base = args
            shift = (atom-a[:, None])*b[:, None]
            partial = np.add.reduceat(shift[self.order], self.starts, axis=0)
            aff = ceilings+shift.sum(0)
            aff[1:] -= 2.*np.cumsum(partial, axis=0)
            maximum = np.argmax(aff, axis=0)
            value = 0.
            der = np.zeros_like(atom)
            for j, (weight, l, r) in enumerate(windows):
                x = atom[:, j]
                error = np.einsum("i,ij->j", b, abs(x[:, None]-q[:, l:r+1]))
                g = fixed[l:r+1]-error
                rank = np.argmin(g)
                value += weight*(aff[maximum[j], j]-g[rank])
                sign = np.where(self.block < maximum[j], -1., 1.)
                der[:, j] = weight*b*(sign+np.sign(x-q[:, l+rank]))
            errors.append(value)
            slopes.append(np.einsum("ij,mij->m", der, base-atom))
        if errors[1] > errors[0]:
            return errors[1], slopes[1]
        return .5*sum(errors), .5*sum(slopes)


@dataclass
class Certificate:
    weights: np.ndarray
    value: float
    lower: float
    dual: np.ndarray
    planes: np.ndarray
    vertices: np.ndarray

    @property
    def gap(self):
        return self.value-self.lower


def optimize(problem, tolerance=1.e-8, steps=400):
    """Minimize a convex piecewise linear objective by supporting planes.

    The dual of the reduced LP puts mass on adverse scenarios. We normalize
    these weights explicitly and take the least column expectation, so the
    lower bound does not rely on the reported optimality status alone.
    """
    if steps <= 0 or tolerance < 0.:
        raise ValueError("Invalid stopping conditions")
    m = problem.m
    planes = [np.zeros(m)]
    vertices = []
    for model in problem.models:
        value, direction = problem.active(model)
        planes.append(value+direction)
        vertices.append(value)
    vertices = np.array(vertices)
    best = int(vertices.argmin())
    x, upper = np.eye(m)[best], float(vertices[best])
    for _ in range(steps):
        matrix = np.array(planes)
        ans = linprog(np.r_[np.zeros(m), 1.],
                      np.column_stack([matrix, -np.ones(len(matrix))]), np.zeros(len(matrix)),
                      [np.r_[np.ones(m), 0.]], [1.], bounds=[(0., None)]*m+[(None, None)],
                      method="highs-ds", options=dict(primal_feasibility_tolerance=1.e-10,
                                                     dual_feasibility_tolerance=1.e-10))
        if not ans.success:
            raise ArithmeticError(ans.message)
        dual = simplex(-ans.ineqlin.marginals)
        lower = np.einsum("i,ij->j", dual, matrix).min()
        z = simplex(ans.x[:-1])
        value, direction = problem.evaluate(z)
        if value < upper:
            upper, x = value, z
        if upper < lower-1.e-8:
            raise ArithmeticError("Inverted optimization bounds")
        if upper-lower <= tolerance:
            return Certificate(x, upper, lower, dual, matrix, vertices)
        planes.append(value+direction)
    raise ArithmeticError("Mixture optimization did not reach the requested tolerance")
