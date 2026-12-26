"""CPU comparison of six regression losses on a common raw or stacked representation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, convolve1d
import torch
from torch import nn
import torch.nn.functional as F

from experiments.local_fit import digest_array


SEEDS = (241, 251, 261)
LOSSES = ("mse", "mae", "lds", "fds", "both", "bmc")
BUCKETS = 100
KERNEL = gaussian_filter1d(np.array([0., 0., 1., 0., 0.]), sigma=2.)
KERNEL /= KERNEL.sum()


def resample(w, seed):
    """A fixed training sample restores design frequencies for in-batch negatives."""
    w = np.asarray(w, float)
    if w.ndim != 1 or not len(w) or not np.isfinite(w).all() or not np.all(w > 0.):
        raise ValueError("Invalid sample weights")
    if w.min() == w.max():
        return np.arange(len(w))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(w))
    cdf = np.cumsum(w[order])
    cdf /= cdf[-1]
    q = (np.arange(len(w))+rng.random())/len(w)
    return order[np.searchsorted(cdf, q, side="right")]


def bins(y):
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Invalid training labels")
    if y.max() == y.min():
        return np.zeros(len(y), np.int64)
    return np.clip(np.floor((y-y.min())/np.ptp(y)*BUCKETS), 0, BUCKETS-1).astype(np.int64)


def lds(b):
    # sqrt_inv from the reference image example, with smoothing after the square root.
    mass = np.sqrt(np.bincount(b, minlength=BUCKETS).astype(float))
    density = convolve1d(mass, KERNEL, mode="constant")
    w = 1./density[b]
    return w/w.mean()


def bmc(pred, target, sigma):
    """Batch Monte Carlo Balanced MSE for scalar responses in standard units."""
    if pred.ndim != 1 or pred.shape != target.shape or sigma.ndim != 0:
        raise ValueError("Expected one label and prediction per record and a scalar sigma")
    scale = 2.*sigma.square()
    distances = torch.square(pred[:, None]-target[None, :])
    return scale.detach()*F.cross_entropy(-distances/scale, torch.arange(len(pred)))


class Moments:
    """Estimate train-only hidden moments, then keep them fixed during the next epoch."""
    def __init__(self, width):
        self.mean = torch.zeros((BUCKETS, width))
        self.var = torch.ones_like(self.mean)
        self.updates = 0

    @torch.no_grad()
    def update(self, z, bucket):
        if (z.ndim != 2 or z.shape[1] != self.mean.shape[1] or len(bucket) != len(z)
                or not torch.isfinite(z).all()):
            raise ValueError("Bad feature panel")
        # Accumulate in double precision. Singleton buckets have zero empirical variance.
        n = torch.bincount(bucket, minlength=BUCKETS)
        used = n > 0
        values = z.double()
        sums = torch.zeros_like(self.mean, dtype=torch.float64).index_add_(0, bucket, values)
        mu = sums/n.clamp_min(1)[:, None]
        ss = torch.zeros_like(mu).index_add_(0, bucket, (values-mu[bucket]).square())
        var = ss/(n-1).clamp_min(1)[:, None]
        retain = .9 if self.updates else 0.
        self.mean[used] = retain*self.mean[used]+(1.-retain)*mu[used].float()
        self.var[used] = retain*self.var[used]+(1.-retain)*var[used].float()
        # SciPy whole-sample symmetry matches torch's reflect padding.
        def smooth(x):
            return torch.from_numpy(convolve1d(x.numpy(), KERNEL, axis=0, mode="mirror"))
        self.center = smooth(self.mean)
        positive = (self.var > 0.) & (self.var.sum(1, keepdim=True) >= 1.e-10)
        ratio = smooth(self.var)/torch.where(positive, self.var, 1.)
        self.factor = torch.where(positive, ratio.clamp(.1, 10.).sqrt(), 1.)
        self.center = torch.where(positive, self.center, self.mean)
        self.valid = positive
        self.updates += 1

    def apply(self, z, bucket):
        if not self.updates:
            return z
        revised = (z-self.mean[bucket])*self.factor[bucket]+self.center[bucket]
        return torch.where(self.valid[bucket], revised, z)


@dataclass
class Sample:
    x: torch.Tensor
    label: torch.Tensor
    offset: torch.Tensor
    center: np.ndarray
    spread: np.ndarray
    ymean: float
    ystd: float
    bucket: torch.Tensor
    weight: torch.Tensor
    rows: str


def matrix(x, center, spread):
    return torch.as_tensor(np.clip((x-center)/spread, -6., 6.), dtype=torch.float32)


def sample(x, y, weight, base, seed):
    y = np.asarray(y, float)
    if (x.ndim != 2 or y.shape != (len(x),) or weight.shape != y.shape
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or (base is not None and (base.shape != y.shape or not np.isfinite(base).all()))):
        raise ValueError("Mismatched inputs to imbalanced regression")
    ix = resample(weight, seed)
    z, t = x[ix], y[ix]
    center = np.mean(z, axis=0, dtype=float)
    spread = np.maximum(.001, np.std(z, axis=0, dtype=float))
    m, s = float(t.mean()), max(1.e-6, float(t.std()))
    u = bins(t)
    offset = np.zeros(len(t)) if base is None else (base[ix]-m)/s
    return Sample(matrix(z, center, spread), torch.tensor((t-m)/s, dtype=torch.float32),
                  torch.tensor(offset, dtype=torch.float32), center, spread, m, s,
                  torch.from_numpy(u), torch.tensor(lds(u), dtype=torch.float32), digest_array(ix))


def fit(data, mode, seed, epochs=24):
    if mode not in LOSSES or not len(data.x) or epochs < 1:
        raise ValueError("Invalid model request")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        encoder = nn.Sequential(nn.Linear(data.x.shape[1], 64), nn.SiLU(),
                                nn.Linear(64, 64), nn.SiLU())
        output = nn.Linear(64, 1)
    layers = nn.Sequential(encoder, output)
    sigma = nn.Parameter(torch.tensor(1.))
    parameters = list(layers.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=.003, weight_decay=.01)
    if mode == "bmc":
        optimizer.add_param_group({"params":[sigma], "lr":.003, "weight_decay":0.})
        parameters = [*parameters, sigma]
    rng = torch.Generator().manual_seed(seed+1)
    adjust = Moments(64) if mode in ("fds", "both") else None
    for epoch in range(epochs):
        for ix in torch.randperm(len(data.x), generator=rng).split(256):
            optimizer.zero_grad(set_to_none=True)
            z = encoder(data.x[ix])
            if adjust is not None:
                z = adjust.apply(z, data.bucket[ix])
            pred = data.offset[ix]+output(z)[:, 0]
            label = data.label[ix]
            if mode == "bmc":
                loss = bmc(pred, label, sigma)
            elif mode == "mae":
                loss = (pred-label).abs().mean()
            else:
                sq = (pred-label).square()
                loss = (sq*data.weight[ix]).mean() if mode in ("lds", "both") else sq.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
            optimizer.step()
            if mode == "bmc":
                with torch.no_grad():
                    sigma.clamp_min_(.01)
        if adjust is not None:
            with torch.no_grad():
                adjust.update(encoder(data.x), data.bucket)
    return layers.eval(), float(sigma.detach()) if mode == "bmc" else None


@torch.no_grad()
def predict(fit_net, data, x, base=None):
    """No bucket membership or FDS statistics are used in this path."""
    if (x.ndim != 2 or x.shape[1] != len(data.center) or not len(x)
            or not np.isfinite(x).all() or (base is not None and base.shape != (len(x),))):
        raise ValueError("Invalid evaluation input")
    y = np.empty(len(x))
    for k in range(0, len(y), 8192):
        sl = slice(k, k+8192)
        z = matrix(x[sl], data.center, data.spread)
        shift = data.ymean if base is None else base[sl]
        y[sl] = shift+fit_net(z)[:, 0].double().numpy()*data.ystd
    if not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite regression output")
    return y
