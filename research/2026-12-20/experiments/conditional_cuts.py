"""P204. Small LP for the conditional CDF result, independent of the fast sweep.

For one interval the allowed sign vector u=1-2F lies in the intersection
of [-1,1]^n with M u <= h at every interior cut. Actual CDFs also require
each component of u to be nonincreasing as the cut increases.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, eye, hstack, vstack


@dataclass
class Game:
    # A constant in the benchmark loss has already been subtracted at each cut.
    edges: np.ndarray
    cdf: np.ndarray
    mass: np.ndarray
    score: np.ndarray
    matrix: np.ndarray
    bound: np.ndarray

    def __post_init__(self):
        for key in ("edges", "cdf", "mass", "score", "matrix", "bound"):
            a = np.asarray(getattr(self, key), float)
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite problem")
            setattr(self, key, a)
        n = self.mass.size
        if (self.edges.ndim != 1 or len(self.edges) < 2 or (np.diff(self.edges) <= 0.).any()
                or not n or self.mass.shape != (n,) or self.score.shape != (n,)
                or (self.mass <= 0.).any() or self.cdf.shape != (len(self.edges)-1, n)
                or (self.cdf < 0.).any() or (self.cdf > 1.).any()
                or (np.diff(self.cdf, axis=0) < 0.).any() or self.bound.ndim != 1
                or self.matrix.shape != (len(self.bound), n)):
            raise ValueError("Invalid conditional CDF problem")

    @classmethod
    def block(cls, lo, hi, mass, score, anchor, matrix, bound):
        a = np.asarray(anchor, float).clip(lo, hi)
        if a.shape != np.shape(mass):
            raise ValueError("Missing anchors")
        knots = np.unique(np.r_[lo, a, hi])
        return cls(knots, knots[:-1, None] >= a, mass, score, matrix, bound)


def diameter(n, share):
    if not 0. <= share <= 1.:
        raise ValueError("Invalid CDF diameter")
    x, y = np.where(~np.eye(n, dtype=bool))
    return np.eye(n)[x]-np.eye(n)[y], np.full(len(x), 2.*share)


def solve(game, linked=True, evaluate=None):
    """Dual game value, with the nested nature of CDFs made optional.

    The dual variables of the hinge inequalities give relaxed binary actions.
    Recover the integral of these actions as one point per row.
    """
    g = game
    edges, a = g.edges, g.cdf
    if evaluate is not None:
        x = np.asarray(evaluate, float)
        if (x.shape != g.mass.shape or not np.isfinite(x).all()
                or (x < edges[0]-1.e-10).any() or (x > edges[-1]+1.e-10).any()):
            raise ValueError("One bounded evaluation per signal is required")
        x = x.clip(edges[0], edges[-1])
        edges = np.union1d(edges, x)
        a = a[np.searchsorted(g.edges, edges[:-1], side="right")-1]
    k, n = a.shape
    m = n*k
    b = (np.diff(edges)[:, None]*g.mass).ravel()
    c = np.tile(g.score, k)
    mat = block_diag([csr_matrix(g.matrix)]*k, format="csr")
    rhs = np.tile(g.bound, k)
    if linked and k > 1:
        monotone = eye(m-n, m, k=n)-eye(m-n, m)
        mat = vstack([mat, monotone])
        rhs = np.r_[rhs, np.zeros(m-n)]
    options = dict(primal_feasibility_tolerance=1.e-9, dual_feasibility_tolerance=1.e-9)
    if evaluate is not None:
        delta = (edges[:-1, None] >= x)-a
        coef = -b*delta.ravel()
        ans = linprog(coef, mat, rhs, bounds=(-1., 1.), method="highs-ds", options=options)
        if not ans.success:
            raise ArithmeticError(ans.message)
        return ans.fun - np.sum(coef*c)
    ident = eye(m)
    A = vstack([hstack([-ident, -ident]), hstack([mat, csr_matrix(mat.shape)])])
    ans = linprog(np.r_[b*a.ravel(), b], A, np.r_[-c, rhs],
                  bounds=[(-1., 1.)]*m+[(0., None)]*m, method="highs-ds", options=options)
    if not ans.success:
        raise ArithmeticError(ans.message)
    u = ans.x[:m].reshape(k, n)
    q = (-ans.ineqlin.marginals[:m]/b).reshape(k, n)
    if (q < -1.e-7).any() or (q > 1.+1.e-7).any():
        raise ArithmeticError("LP returned an invalid relaxed decision")
    x = edges[-1]-np.einsum("i,ij->j", np.diff(edges), q.clip(0., 1.))
    return ans.fun-np.sum(b*c*a.ravel()), x, u


def crossing():
    """The third conditional CDF is halfway between the first two."""
    a = np.array([[1., 1., -2.], [-1., -1., 2.]])
    return Game.block(0., 2., [1., 3., 6.], [-1., 0., 0.],
                      [0., 1., 2.], a, [0., 0.])
