"""Capacity, shape restrictions, supervision and pre-arrival noise controls for the static head."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.response import ResponseHead, ResponseOutput

KINDS = ("conditional", "uniform", "unrestricted", "monotone", "concave", "variance",
         "floor", "supervised", "auxiliary", "measured")
SUPERVISED = ("supervised", "auxiliary")


def power_sum(log_signal, log_noise):
    """Return log10 of RMS when signal and background powers add."""
    k = 2*math.log(10)
    return torch.logaddexp(k*log_signal, k*log_noise)/k


class VariantHead(ResponseHead):
    def __init__(self, dim, base_prior, variant):
        if variant not in KINDS:
            raise ValueError("Unknown ablation")
        super().__init__(dim, base_prior*0. if variant=="uniform" else base_prior, "static")
        self.variant = variant
        self.reg = nn.Identity()
        size = dict(unrestricted=21, monotone=20, concave=7, variance=21,
                    floor=1, supervised=1, auxiliary=1).get(variant)
        if size is not None:
            self.reg = nn.Linear(dim, size)
            nn.init.zeros_(self.reg.weight)
            nn.init.zeros_(self.reg.bias)
        # A fixed integration matrix avoids dependencies on device-specific cumulative sums.
        left = torch.arange(20).float()*.5-.5
        integral = (self.bins[None]-left[:,None]).clamp(0,.5)
        self.register_buffer("integral", integral-integral[:,40:41])
        knees = torch.linspace(3.5,7.5,7)[:,None]
        hinge = .3*F.softplus((self.bins[None]-knees)/.3)
        self.register_buffer("hinges",hinge-hinge[:,40:41])

    def forward(self, h, amplitude, duration, background=None):
        base = super().forward(h, amplitude, duration)
        v = self.variant
        if background is not None and v!="measured":
            raise ValueError("Only the measured control accepts a background at inference")
        if v in ("uniform","conditional"):
            return base, None
        scale, loc, n = base.scale, base.loc, None
        x = self.reg(h)
        intercept = base.loc[:,40:41]
        if v=="unrestricted":
            # Center at the pivot for identifiability and start with slope 0.75.
            loc = intercept+.75*(self.bins-3.5)+(x-x[:,8:9])@self.basis
        elif v=="monotone":
            slopes = 1.8*torch.sigmoid(x+math.log(.75/(1.8-.75)))
            loc = intercept+slopes@self.integral
        elif v=="concave":
            mixture = x.softmax(-1)@self.hinges
            loc = intercept+base.beta*((self.bins-3.5)-(1-base.floor)*mixture)
        elif v=="variance":
            scale = .06+(base.scale-.06)*torch.exp(2*torch.tanh((x@self.basis)/2))
        elif v in ("floor","supervised","auxiliary","measured"):
            if v=="measured":
                if background is None or background.shape!=amplitude.shape:
                    raise ValueError("Need one measured log background per recording")
                n = background
            else:
                n = x[:,0]-7.
            if v!="auxiliary":
                loc = power_sum(loc,n[:,None])
        return ResponseOutput(self.bins,base.prior,loc,scale,amplitude,
                              base.beta,base.floor,base.knee),n


class VariantModel(nn.Module):
    def __init__(self, n_static, width, base_prior, variant):
        super().__init__()
        from models import Trunk
        self.trunk = Trunk(n_static, False, width_mult=width)
        self.head = VariantHead(self.trunk.out_dim,base_prior,variant)

    def forward(self, shape, amplitude, inv, station, duration, background=None):
        return self.head(self.trunk(shape,amplitude,inv,station,duration),amplitude,
                         duration,background)
