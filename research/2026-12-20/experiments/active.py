"""A paired no-increase check on a continuum of steps, using calibrated labels.

These are optional, separate procedures, never a source of tuning labels for
the five historical comparisons. Sampling assumptions are in docs/active.md.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp

BETS = np.array([.005, .01, .02, .04, .08, .15, .25, .40, .60, .80, .95])


def slope(y, r, d, s):
    """D(r+s*d,r;y)/s, including the right derivative at zero."""
    if not np.isfinite(s) or not (0 <= s <= 1) or np.any(d<0):
        raise ValueError("Step or direction outside the proposed segment")
    excess = y-r
    if s == 0:
        return np.where(excess > 0, -d, d)
    return d-2*np.minimum(d, np.maximum(excess, 0.)/s)


def log_wealth(scores, bets=BETS):
    """Rows are independent experiment replicates. Last axis is the draw number."""
    v = np.asarray(scores, float)
    bets = np.asarray(bets, float)
    if (not np.isfinite(v).all() or np.any(np.abs(v)>1+1.e-11) or bets.ndim!=1
            or not len(bets) or not np.isfinite(bets).all() or np.max(bets)>=1 or np.min(bets)<=0):
        raise ValueError("A bounded score and fixed fractions in (0,1) are required")
    return logsumexp(np.stack([np.log1p(-b*v).sum(-1) for b in bets]), axis=0)-np.log(len(bets))


def step_from_draws(get, delta=.05, iterations=25):
    """Invert a nested family of tests for one pre-specified direction.

    get(s) must use exactly the same sampled labels at every s. It returns
    normalized scores of the queried units in the range [-1,1].
    """
    if not 0 < delta < 1 or iterations<1:
        raise ValueError("Invalid confidence or iteration count")
    def accept(s):
        return bool(log_wealth(get(s)) >= -np.log(delta))
    if accept(1.):
        return 1.
    if not accept(0.):
        return 0.
    left, right = 0., 1.
    for j in range(iterations):
        m = .5*(left+right)
        if accept(m):
            left = m
        else:
            right = m
    return left


@dataclass
class Grid:
    steps: np.ndarray
    groups: np.ndarray
    mass: np.ndarray
    n: np.ndarray
    nh: np.ndarray
    score: np.ndarray
    high: np.ndarray
    N: int
    Nh: int

    @classmethod
    def from_population(cls, y, r, a, group, threshold, steps):
        """Prepare score tables for *simulation* on a fixed, fully labelled archive."""
        y, r, a, group, steps = [np.asarray(x) for x in (y,r,a,group,steps)]
        if (y.ndim!=1 or not len(y) or any(x.shape!=y.shape for x in [r,a,group])
                or not all(np.isfinite(x).all() for x in (y,r,a,steps)) or (a<r).any()
                or steps.ndim!=1 or not len(steps) or steps[0]!=0 or steps[-1]!=1
                or (np.diff(steps) <= 0).any()):
            raise ValueError("Invalid population or step grid")
        d = a-r
        high = y >= threshold
        groups, g = np.unique(group, return_inverse=True)
        w = np.bincount(g, weights=d, minlength=len(groups))
        moved = w>0
        n = np.bincount(g)[moved]
        nh = np.bincount(g[high], minlength=len(groups))[moved]
        ids = np.flatnonzero(d>0)
        ix = np.cumsum(moved)[g[ids]]-1
        yl, rl, dl, hi = y[ids], r[ids], d[ids], high[ids]
        w = w[moved]
        scores = np.empty((len(steps), len(w)))
        tail = np.empty_like(scores)
        for k, s in enumerate(steps):
            delta = slope(yl, rl, dl, s)
            scores[k] = np.bincount(ix, weights=delta, minlength=len(w))/w
            tail[k] = s*np.bincount(ix[hi], weights=delta[hi], minlength=len(w))
        if scores.size and ((np.diff(scores, axis=0)<-1.e-10).any() or
                            np.max(np.abs(scores))>1.+1.e-11):
            raise ArithmeticError("Bad score table")
        return cls(steps, groups[moved], w, n, nh, scores, tail, len(y), int(high.sum()))

    def draw(self, n, trials, seed, weighted=True):
        if n<1 or trials<1 or not len(self.mass):
            raise ValueError("Need positive draw count, replicates and at least one move")
        prob = self.mass/self.mass.sum() if weighted else None
        return np.random.default_rng(seed).choice(len(self.mass), size=(trials,n), p=prob)

    def select(self, draws, delta, weighted=True):
        if (draws.ndim!=2 or not 0 < delta < 1 or not draws.size
                or draws.min()<0 or draws.max()>=len(self.mass)):
            raise ValueError("Invalid design")
        scale = 1. if weighted else self.mass[draws]/self.mass.max()
        left = np.zeros(len(draws), int)
        right = np.full(len(draws), len(self.steps), int)
        while (left+1 < right).any():
            j = (left+right)//2
            ok = (log_wealth(self.score[j[:, None], draws]*scale) >= -np.log(delta))
            left = np.where(ok,j,left)
            right = np.where(ok,right,j)
        return left

    def results(self, draws, indices):
        # Counts and the unqueried-subset diagnostics use each sampled unit once.
        total = self.steps*np.sum(self.score*self.mass, axis=1)
        tail = self.high.sum(1)
        for row, k in zip(draws, indices):
            unique = np.unique(row)
            n_seen, nh_seen = self.n[unique].sum(), self.nh[unique].sum()
            observed = self.steps[k]*np.sum(self.score[k,unique]*self.mass[unique])
            high_seen = self.high[k,unique].sum()
            yield dict(step=self.steps[k], unique_groups=len(unique), seen_records=n_seen,
                       seen_high=nh_seen, full_delta=total[k]/self.N,
                       full_high=tail[k]/self.Nh if self.Nh else np.nan,
                       unseen_delta=((total[k]-observed)/(self.N-n_seen)
                                     if self.N>n_seen else np.nan),
                       unseen_high=((tail[k]-high_seen)/(self.Nh-nh_seen)
                                    if self.Nh>nh_seen else np.nan))
