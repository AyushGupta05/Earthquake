"""A shape-conditioned amplitude model with ordered, potentially saturating odds.

The neural trunk never sees the overall amplitude. Coordinates are log10 RMS
in SI units and catalogue magnitude. See docs/response.md for assumptions.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FAMILIES = ("linear", "static", "clock")


def training_prior(y):
    y = np.asarray(y, dtype=float)
    if y.ndim!=1 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Invalid training magnitudes")
    n = np.bincount(np.rint((y+.5)*10).clip(0,100).astype(int), minlength=101)
    # A weak empirical base rate, smoothed over 0.2 magnitude, and nonzero everywhere.
    p = np.convolve(n, np.exp(-.5*(np.arange(-8,9)/2)**2), mode="same")+.05
    return torch.tensor(np.log(p/p.sum()), dtype=torch.float32)


def response(mag, beta, floor, knee, pivot=3.5, smooth=.30):
    """Continuous amplitude response with a smooth change between positive slopes."""
    hinge = smooth*(F.softplus((mag-knee)/smooth)-F.softplus((pivot-knee)/smooth))
    return beta*((mag-pivot)-(1-floor)*hinge)


def log_likelihood(amplitude, location, scale):
    return -.5*((amplitude-location)/scale)**2 - torch.log(scale) - .5*math.log(2*math.pi)


class ResponseOutput:
    def __init__(self, bins, prior, loc, scale, amplitude, beta, floor, knee):
        self.bins, self.prior = bins, prior.log_softmax(-1)
        self.loc, self.scale, self.amp = loc, scale, amplitude
        self.beta, self.floor, self.knee = beta, floor, knee
        self.lp = log_likelihood(amplitude[:, None], loc, scale)
        self.logp = (self.prior+self.lp).log_softmax(-1)
        self.p = self.logp.exp()

    def cdf(self, edges):
        part = ((edges[None]-(self.bins[:, None]-.05))/.1).clamp(0.,1.)
        return self.p @ part

    def losses(self, y):
        idx = ((y+.5)*10).round().long().clamp(0,100)[:,None]
        return torch.stack([-x.gather(1,idx).mean() for x in [self.logp, self.prior, self.lp]])


class ResponseHead(nn.Module):
    def __init__(self, dim, base_prior, kind):
        super().__init__()
        if kind not in FAMILIES or base_prior.shape != (101,):
            raise ValueError("Bad response head")
        self.kind = kind
        self.register_buffer("base_prior", base_prior.float())
        self.register_buffer("bins", torch.arange(-5, 96).float()/10)
        # Piecewise-linear log-prior residual on knots 0.5 units apart.
        mesh = torch.arange(101).float()/5
        self.register_buffer("basis", (1-(mesh[None, :]-torch.arange(21)[:, None]).abs()).clamp_min(0))
        self.register_buffer("time_term", 2*torch.log10(torch.tensor([1., 3., 5.])))
        self.knee_logit = nn.Parameter(torch.zeros(()))
        self.out = nn.Linear(dim, 25)

    def forward(self, h, amplitude, duration):
        v = self.out(h)
        prior = self.base_prior+(5*torch.tanh(v[:,4:]/5))@self.basis
        mu = -6.+v[:,0:1]
        scale = .06+F.softplus(v[:,1:2])
        beta = .15+1.65*torch.sigmoid(v[:,2:3])
        floor = .05+.95*torch.sigmoid(v[:,3:4])
        offset = self.time_term[duration][:,None]
        knee = (3.8+3.4*torch.sigmoid(self.knee_logit))+(offset if self.kind=="clock" else offset*0)
        if self.kind=="linear":
            floor = floor*0.+1.
        g = response(self.bins, beta, floor, knee)
        return ResponseOutput(self.bins, prior, mu+g, scale, amplitude, beta, floor, knee)


class ResponseModel(nn.Module):
    def __init__(self, n_static, width, base_prior, kind):
        super().__init__()
        from models import Trunk
        self.trunk = Trunk(n_static, False, width_mult=width)
        self.head = ResponseHead(self.trunk.out_dim, base_prior, kind)

    def forward(self, shape, amplitude, inv, station, duration):
        features = self.trunk(shape, amplitude, inv, station, duration)
        return self.head(features, amplitude, duration)
