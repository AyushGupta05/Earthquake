"""P125. Compute the best fold-constant MAE at a matched high-label saving."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Solution:
    alpha: np.ndarray
    mae: float
    lower: float
    saving: float
    required: float
    price: float


class Frontier:
    """At most one partial segment in an optimal allocation across all groups."""
    def __init__(self, r, u, y, high, group):
        r, u, y = [np.asarray(z, float) for z in (r, u, y)]
        high, group = map(np.asarray, (high, group))
        if (r.ndim != 1 or not len(r) or any(z.shape != r.shape for z in (u, y, high, group))
                or high.dtype != bool or not high.any() or group.dtype.kind not in "iu"
                or not all(np.isfinite(z).all() for z in (r, u, y))
                or np.any(u < r) or np.any(high & (u > r) & (u > y))):
            raise ValueError("Invalid intervals or groups")
        self.r, self.u, self.y, self.high = r, u, y, high
        self.groups, self.ix = np.unique(group, return_inverse=True)
        self.w = u-r
        self.base = np.sum(abs(y-r), dtype=np.longdouble)
        capacity = np.zeros(len(self.groups), np.longdouble)
        group_id, widths, slopes = [], [], []
        for i in range(len(self.groups)):
            sel = (self.ix == i) & (u > r)
            if not sel.any():
                continue
            capacity[i] = np.sum(self.w[sel & high], dtype=np.longdouble)
            x = (np.clip(y[sel], r[sel], u[sel])-r[sel])/self.w[sel]
            order = np.argsort(x)
            weight = self.w[sel][order]
            cum = np.r_[np.longdouble(0.), np.cumsum(weight, dtype=np.longdouble)]
            lengths = np.diff(np.r_[0., x[order], 1.])
            positive = lengths > 0.
            widths.append(lengths[positive].astype(np.longdouble))
            slopes.append((2*cum-cum[-1])[positive])
            group_id.append(np.full(int(positive.sum()), i, dtype=int))
        empty = [np.empty(0, dtype=int)]
        self.capacity = capacity
        self.group = indices = np.concatenate(group_id or empty)
        self.length = np.concatenate(widths or empty)
        self.slope = np.concatenate(slopes or empty)
        self.h = capacity[indices]
        self.free = self.slope <= 0.
        self.free_gain = np.sum((self.h*self.length)[self.free], dtype=np.longdouble)
        active = np.flatnonzero((self.h > 0.) & ~self.free)
        price = self.slope[active]/self.h[active]
        order = np.argsort(price, kind="stable")
        self.index = active[order]
        self.prices = price[order]
        self.total = np.cumsum((self.h*self.length)[self.index], dtype=np.longdouble)

    def best(self, x):
        """Primal and Lagrange-dual ordinary MAE at the candidate's high saving."""
        x = np.asarray(x, float)
        if (x.shape != self.r.shape or not np.isfinite(x).all() or (x < self.r).any()
                or (x > self.u).any()):
            raise ValueError("Candidate outside the feasible segment")
        amount = np.sum((x-self.r)[self.high], dtype=np.longdouble)
        required = min(amount, self.capacity.sum())
        cost = max(np.longdouble(0.), required-self.free_gain)
        lengths = self.length*self.free
        price = np.longdouble(0.)
        if cost > 0. and len(self.total):
            k = min(len(self.index)-1, int(np.searchsorted(self.total, cost)))
            j = self.index[k]
            price = self.prices[k]
            prior = self.index[:k]
            lengths[prior] = self.length[prior]
            lengths[j] = min(self.length[j], (cost-(self.total[k-1] if k else 0.))/self.h[j])
        alpha = np.zeros(len(self.groups), np.longdouble)
        np.add.at(alpha, self.group, lengths)
        alpha = np.clip(alpha.astype(float), 0., 1.)
        prediction = np.clip(self.r+self.w*alpha[self.ix], self.r, self.u)
        saved = np.sum((prediction-self.r)[self.high], dtype=np.longdouble)
        n, m = len(x), int(self.high.sum())
        mae = np.mean(abs(self.y-prediction), dtype=np.longdouble)
        reduced = self.slope-price*self.h
        lower = (self.base+price*required+
                 np.sum(self.length*np.minimum(0., reduced), dtype=np.longdouble))/n
        if (not all(np.isfinite(z) for z in (mae, lower, price, saved))
                or abs(mae-lower) > 1.e-9 or saved < amount-1.e-11*m):
            raise ArithmeticError("Failed allocation certificate")
        return Solution(alpha, float(mae), float(lower), float(saved/m), float(amount/m), float(price))
