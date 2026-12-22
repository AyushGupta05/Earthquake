"""P227. Optimizing over user prices with each class MAE on its own scale."""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import linprog

from experiments.price_design import check_prices


@dataclass(frozen=True)
class MenuSolution:
    masses: np.ndarray
    lower: float
    dual: np.ndarray
    pairs: np.ndarray
    iterations: int
    hypotheses: int
    uniform_cost: float

    @property
    def cost(self):
        return float(self.masses.sum())


def types(t, low):
    """Resource fraction and n x types x n regret at the cheapest switches."""
    u = np.unique(np.r_[0., t, 1.])
    g = u[:, None]-t
    # An error at j needs the corresponding contiguous block of prices.
    yes = np.triu(np.ones((len(t), len(t))))
    cross = (yes[:, None, :]*np.maximum(g, 0.)[None, :, :] +
             yes.T[:, None, :]*np.maximum(-g, 0.)[None, :, :])
    # Below T a low label within its class can require a higher report
    # at *all* prices. Above T use the reflected within-class alternative.
    extra = yes.T*(1.-t) if low else yes*t
    return np.r_[u, 1. if low else 0.], np.concatenate([cross, extra[:, None, :]], axis=1)


class Menu:
    """Separate the normalized inequalities for all target prices in the menu."""
    def __init__(self, prices):
        self.t = check_prices(prices)
        # Hypotheses are resource-extreme one- and two-atom populations.
        spectra, pairs = [], []
        offset = 0
        for low in (True, False):
            r, q = types(self.t, low)
            spectra.append(q)
            v = np.arange(len(r))
            first = v[r < .5]
            second = v[r > .5]
            i, j = np.repeat(first, len(second)), np.tile(second, len(first))
            a = (2.*r[j]-1.)/(r[j]-r[i])
            b = (1.-2.*r[i])/(r[j]-r[i])
            w = 1./np.maximum(r, 1.-r)
            pairs.append((np.r_[v, i]+offset, np.r_[v, j]+offset, np.r_[w, a],
                          np.r_[np.zeros(len(v)), b]))
            offset += len(r)
        self.q = np.concatenate(spectra, axis=1)
        self.i, self.j, self.a, self.b = (np.concatenate(x) for x in zip(*pairs))
        d = np.diagonal(self.q, axis1=0, axis2=2).T
        self.d = d[:, self.i]*self.a+d[:, self.j]*self.b
        self.scale = np.where(self.d > 0., self.d, 1.)

    def integrals(self, masses):
        s = np.einsum("ijk,k->ij", self.q, masses)
        return s[:, self.i]*self.a+s[:, self.j]*self.b

    def rows(self, coords):
        price, pair = np.asarray(coords, int).T
        q = (self.q[price, self.i[pair]]*self.a[pair, None]+
             self.q[price, self.j[pair]]*self.b[pair, None])
        return q/self.scale[price, pair, None], self.d[price, pair]

    def solve(self, tolerance=1.e-9, max_steps=400):
        n = len(self.t)
        table = set()
        # The sharp constant for equal averaging is also the first diagnostic.
        s = self.integrals(np.full(n, 1./n))
        ratios = self.d**2/np.where(s > 0., s, 1.)
        table.update((j, int(k)) for j, k in enumerate(ratios.argmax(axis=1)))
        for it in range(1, max_steps+1):
            entries = np.array(sorted(table))
            q, r = self.rows(entries)
            result = linprog(np.ones(n), A_ub=-q, b_ub=-r, method="highs",
                             options={"dual_feasibility_tolerance": 1.e-10,
                                      "primal_feasibility_tolerance": 1.e-10})
            if not result.success:
                raise ArithmeticError(result.message)
            x = np.maximum(0., result.x)
            err = self.d-self.integrals(x)/self.scale
            col = np.argmax(err, axis=1)
            worst = err[np.arange(n), col]
            if worst.max() <= tolerance:
                # Every positive normalized constraint at j has coefficient 1 at j.
                x += np.maximum(worst, 0.)+2.e-14
                y = np.maximum(0., -result.ineqlin.marginals)
                y /= max(1., np.einsum("ij,i->j", q, y).max())+2.e-14
                lower = float(np.sum(y*r))
                if (not np.isfinite(lower+x.sum()) or lower > x.sum()+1.e-10 or
                        x.sum()-lower > n*tolerance+1.e-7 or
                        np.max(self.d**2-self.integrals(x)) > 1.e-12):
                    raise ArithmeticError("Failed menu certificate")
                return MenuSolution(x, lower, y, entries, it, self.d.size, float(ratios.max()))
            previous = len(table)
            table.update((j, int(k)) for j, k in enumerate(col) if worst[j] > tolerance)
            if len(table) == previous:
                raise ArithmeticError("Repeated violated inequality")
        raise ArithmeticError("No price design within iteration limit")


class Continuous:
    """Approximate the analytic design. Integrate by the auxiliary variable x."""
    def __init__(self):
        def derivative(x, y):
            v = y[0]
            return [((3.-2.*v)*x/(1.-2.*v)-1.)/(8.*(1.-v))]

        solve = solve_ivp(derivative, [1./3., 0.], [0.], method="DOP853",
                          dense_output=True, rtol=1.e-12, atol=1.e-15)
        if not solve.success:
            raise ArithmeticError(solve.message)
        self._solution = solve.sol
        self.support = self.point(0.)
        self.extra = self.integral(0., 1./3.)
        self.moment = (self.extra-1./9.)/2.
        self.atom = 11./9.+self.moment
        self.cost = 4.+2.*(self.atom+self.extra)

    def point(self, x):
        return self._solution(x)[0]

    def integral(self, lo, hi):
        return quad(lambda x: 2.*x/(1.-2.*self.point(x)), lo, hi,
                    epsabs=1.e-13, epsrel=1.e-12)[0]

    def quadrature(self, order=64):
        """Legendre rule for the interior and each extra piece, plus the two atoms."""
        if not isinstance(order, (int, np.integer)) or order < 1:
            raise ValueError("Positive quadrature order required")
        t, w = np.polynomial.legendre.leggauss(order)
        x = (1.+t)/6.
        v = self.point(x)
        e = (w/6.)*2.*x/(1.-2.*v)
        grid = np.r_[0., v, (1.+t)/2., 1.-v, 1.]
        weights = np.r_[self.atom, e, 2.*w, e, self.atom]
        ix = np.argsort(grid)
        return grid[ix], weights[ix]/self.cost
