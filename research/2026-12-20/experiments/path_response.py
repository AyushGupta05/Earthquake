"""Shape-conditioned Gaussian path mixture with monotone marginal magnitude odds."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.response import ResponseHead, log_likelihood, response

K = 5
VARIANTS = ("bounded", "wide", "latent", "auxiliary")


def distance_targets(hyp, train):
    """Equal-frequency, possibly tied distance boundaries on training records only."""
    h = np.asarray(hyp, float)
    good = np.isfinite(h) & (h>0)
    fit = np.asarray(train)[good[train]]
    if not len(fit):
        raise ValueError("No valid training distances")
    thresholds = np.quantile(h[fit], np.arange(1,K)/K)
    labels = np.where(good, np.searchsorted(thresholds, h, side="left"), -1)
    return labels, thresholds


class PathOutput:
    def __init__(self, bins, prior, loc, scale, amplitude, weights, offsets):
        # weights are logits. offsets are dimensionless displacements in SD units.
        self.bins = bins
        self.prior = prior.log_softmax(-1)
        self.logw = weights.log_softmax(-1)
        locations = loc[:,:,None] + (scale*offsets)[:,None,:]
        self.cond = log_likelihood(amplitude[:,None,None], locations, scale[:,:,None])
        self.joint = self.cond+self.logw[:,None,:]
        self.lp = self.joint.logsumexp(2)
        self.logp = (self.prior+self.lp).log_softmax(-1)
        self.p = self.logp.exp()
        self.offsets = offsets
        self.scale = scale

    def cdf(self, edges):
        frac = ((edges[None]-(self.bins[:, None]-.05))/.1).clamp(0.,1.)
        return self.p @ frac

    def losses(self, y, distance, mode):
        # No station's true distance enters inference. Auxiliary is the control
        # with a distance classifier, independent of amplitude likelihood.
        idx = ((y+.5)*10).round().long().clamp(0,100)
        rows = torch.arange(len(y),device=y.device)
        amp = self.lp[rows,idx]
        d = distance.clamp_min(0)
        if mode in ("bounded","wide"):
            joint = torch.where(distance>=0, self.joint[rows,idx,d], amp)
        elif mode=="auxiliary":
            joint = amp+torch.where(distance>=0, self.logw[rows,d], 0.)
        elif mode=="latent":
            joint = amp
        else:
            raise ValueError(mode)
        return torch.stack([-self.logp[rows,idx].mean(), -self.prior[rows,idx].mean(), -joint.mean()])


class PathHead(ResponseHead):
    def __init__(self, dim, prior, mode, shape="static"):
        if mode not in VARIANTS or shape not in ("static","linear","clock"):
            raise ValueError("Unknown path model")
        super().__init__(dim, prior, shape)
        self.mode = mode
        self.path = nn.Linear(dim,K+1)
        self.register_buffer("ranks", torch.linspace(.5,-.5,K))

    def forward(self, h, amplitude, duration):
        p = self.path(h)
        span = (6. if self.mode=="wide" else 2.)*p[:,:1].sigmoid()
        if self.mode=="auxiliary":
            span = 0.*span
        v = self.out(h)
        prior = self.base_prior + (5*torch.tanh(v[:,4:]/5))@self.basis
        scale = .06+F.softplus(v[:,1:2])
        beta = .15+1.65*torch.sigmoid(v[:,2:3])
        floor = .05+.95*torch.sigmoid(v[:,3:4])
        if self.kind=="linear":
            floor = 1.+floor*0.
        knee = 3.8+3.4*self.knee_logit.sigmoid()
        if self.kind=="clock":
            knee = knee + self.time_term[duration][:,None]
        g = response(self.bins,beta,floor,knee)
        loc = -6.+v[:,:1]+g
        return PathOutput(self.bins, prior, loc, scale, amplitude, p[:,1:], span*self.ranks)


class PathModel(nn.Module):
    def __init__(self, static, width, prior, mode, shape="static"):
        super().__init__()
        from models import Trunk
        self.trunk = Trunk(static, False, width_mult=width)
        self.head = PathHead(self.trunk.out_dim, prior, mode, shape)

    def forward(self, shape, amplitude, inv, station, duration):
        z = self.trunk(shape, amplitude, inv, station, duration)
        return self.head(z, amplitude, duration)
