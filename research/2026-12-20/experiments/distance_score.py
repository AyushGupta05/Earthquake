"""P274. Proper forecast losses on a grid with separate membership at the boundary."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from experiments.landmark import block_split
from experiments.mean_intervals import RATIO


PRIMARY = "distance"
POWERS = {PRIMARY:1., "quarter":.25, "half":.5, "three_quarters":.75, "square":2.}
MODES = (*POWERS, "signed", "opposite", "brier", "outcome", "threshold", "crps", "log")


@dataclass(frozen=True)
class Grid:
    t: float

    def __post_init__(self):
        if not np.isfinite(self.t) or not -1. < self.t < 9. or self.t*10 != round(self.t*10):
            raise ValueError("Threshold must be an interior grid point")

    @property
    def cut(self):
        return int(round(self.t*10))+11

    @property
    def nodes(self):
        return np.insert(np.arange(-10, 91)/10., self.cut-1, self.t)

    def target(self, y):
        """Linear split with the inclusive copy chosen at equality."""
        x = self.nodes
        if (y.ndim != 1 or not len(y) or not np.isfinite(y).all()
                or y.min() < x[0] or y.max() > x[-1]):
            raise ValueError("Outcome outside the discrete score support")
        left = np.minimum(len(x)-2, np.searchsorted(x, y, side="right")-1)
        u = (y-x[left])/(x[left+1]-x[left])
        z = np.zeros((len(y), len(x)))
        z[np.arange(len(y)), left] = 1.-u
        z[np.arange(len(y)), left+1] = u
        if (not np.allclose((z*x).sum(axis=1), y, atol=1.e-13, rtol=0.)
                or not np.array_equal(z[:, self.cut:].sum(axis=1), (y >= self.t))):
            raise ArithmeticError("The split changed a label or high class")
        return z

    def prior(self, b):
        bias = -np.sqrt(.04+(self.nodes-b[:, None])**2)/.38
        bias[:, self.cut-1:self.cut+1] -= np.log(2.)
        return bias

    def decisions(self, mass):
        """Find weighted medians in the original CDF using translated levels."""
        if (mass.ndim != 2 or mass.shape[1] != len(self.nodes) or not len(mass)
                or not np.isfinite(mass).all() or (mass < 0.).any()
                or not np.allclose(mass.sum(axis=1), 1., rtol=1.e-6, atol=1.e-9)):
            raise ValueError("Expect normalized distributions on the tagged grid")
        cdf = np.cumsum(mass, axis=1, dtype=float)
        cdf /= cdf[:, -1:]
        low = cdf[:, self.cut-1]
        price = RATIO[None, :]
        level = (low[:, None]+price*(1.-low[:, None]))*.5
        level = np.minimum(level, low[:, None]+(level-low[:, None])/price)
        # Batched binary search returns the first index with CDF >= the translated level.
        left = np.zeros_like(level, dtype=int)
        right = np.full_like(left, cdf.shape[1]-1)
        row = np.arange(len(cdf))[:, None]
        while np.any(left < right):
            mid = (left+right)//2
            lower = cdf[row, mid] < level
            left = np.where(lower, mid+1, left)
            right = np.where(lower, right, mid)
        return left.astype(np.uint8)


def cumulative_score(p, z, widths):
    """Squared CDF difference. The soft-target constant is irrelevant in training."""
    return ((p-z).cumsum(1)[:, :-1].square()*widths).sum(1)


class Loss:
    def __init__(self, grid, mode, dtype=torch.float32):
        if mode not in MODES:
            raise ValueError("Unknown training score")
        self.mode = mode
        self.x = torch.tensor(grid.nodes-grid.t, dtype=dtype)
        self.high = (torch.arange(len(self.x)) >= grid.cut).to(dtype)
        self.w = 1.+3.*self.high
        self.width = torch.diff(self.x)
        if mode == "threshold":
            self.width *= 1.+3.*self.high[:-1]

    @staticmethod
    def auxiliary(p, z, f, w):
        mass = p*w
        a = (mass*f).sum(1, keepdim=True)/mass.sum(1, keepdim=True)
        return (w*z*(a-f).square()).sum(1)

    def __call__(self, logits, z, scale):
        if self.mode == "log":
            return -(z*logits.log_softmax(1)).sum(1)
        p = logits.softmax(1)
        base = cumulative_score(p, z, self.width)
        if self.mode in ("crps", "threshold"):
            return base
        if self.mode == "brier":
            return base+4.*((p-z)*self.high).sum(1).square()
        if self.mode == "outcome":
            a, b = p*self.w, z*self.w
            wa, wb = a.sum(1, keepdim=True), b.sum(1, keepdim=True)
            return base+.25*wb[:, 0]*cumulative_score(a/wa, b/wb, self.width)
        f = self.x/scale[:, None]
        if self.mode in POWERS:
            f = f.abs().pow(POWERS[self.mode])
        extra = self.auxiliary(p, z, f, self.w)
        if self.mode == "opposite":
            extra = .5*(extra+self.auxiliary(p, z, f, 5.-self.w))
        return base+.25*extra


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def standardize(x, mean, scale):
    return tensor(np.clip((x-mean)/scale, -6., 6.))


def learn(grid, mode, train, y, w, seed, epochs=8):
    b, x = train
    if (b.shape != y.shape or w.shape != y.shape or len(x) != len(y)
            or x.ndim != 2 or not np.isfinite(x).all() or not np.isfinite([b, w]).all()
            or not (w > 0.).all() or epochs < 1):
        raise ValueError("Bad training inputs")
    target = tensor(grid.target(y))
    mean = np.mean(x, axis=0, dtype=float)
    std = np.maximum(.001, np.std(x, axis=0, dtype=float))
    features = standardize(x, mean, std)
    weight = tensor(w/w.mean())
    scale = tensor(np.maximum(.5, abs(grid.t-b)))
    prior = tensor(grid.prior(b))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 64),
                            nn.SiLU(), nn.Linear(64, len(grid.nodes)))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    loss = Loss(grid, mode)
    rng = torch.Generator().manual_seed(seed+1)
    for _ in range(epochs):
        for ix in torch.randperm(len(x), generator=rng).split(512):
            optimizer.zero_grad(set_to_none=True)
            values = loss(net(features[ix])+prior[ix], target[ix], scale[ix])
            (weight[ix]*values).mean().backward()
            optimizer.step()
    return net.eval(), mean, std


@torch.no_grad()
def predict(grid, fitted, panel):
    net, mean, std = fitted
    b, x = panel
    if (x.ndim != 2 or x.shape != (len(b), len(mean)) or not len(b)
            or not np.isfinite(b).all() or not np.isfinite(x).all()):
        raise ValueError("Bad prediction inputs")
    data = standardize(x, mean, std)
    logits = net(data)+tensor(grid.prior(b))
    return logits.double().softmax(1).numpy()


def holdout(grid, mode, train, y, w, groups, seed):
    if groups.shape != y.shape:
        raise ValueError("Missing sequence identifiers")
    split = block_split(groups)
    before = np.full((len(y), len(grid.nodes)), np.nan)
    def take(mask):
        return tuple(v[mask] for v in train)
    for fold in range(3):
        fit = split != fold
        model = learn(grid, mode, take(fit), y[fit], w[fit], seed+10*fold)
        before[~fit] = predict(grid, model, take(~fit))
    if not np.isfinite(before).all():
        raise ArithmeticError("Incomplete out-of-block predictions")
    return before, learn(grid, mode, train, y, w, seed+30)
