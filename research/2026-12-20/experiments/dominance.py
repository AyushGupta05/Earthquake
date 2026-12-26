"""Robust absolute-error decisions that cannot hurt any upper-tail outcome.

The density-ratio envelope is an assumption, not an estimated confidence set.
The pointwise dominance property does not depend on the envelope being true.
"""
import numpy as np

from experiments.projection import UniformBins, preserve_alert


class Dominance:
    """A batch of pointwise admissible intervals and least-favorable laws."""

    def __init__(self, cdf: UniformBins, reference, threshold, rho):
        self.F = cdf
        self.r = cdf.vector(reference)
        self.t = cdf.vector(threshold)
        self.rho = cdf.vector(rho)
        if (self.rho < 1).any():
            raise ValueError("Ratio bound must be at least one")
        # At the point of contact of the two CDF bounds, density switches.
        self.switch = cdf.quantile(1/(1+self.rho))
        self.ur = self.area(self.r)
        self.ut = self.area(self.t)
        self.cut = self.cdf(self.t)
        self.mass = (1-self.cut).clip(0, 1)

    @property
    def cap(self):
        return np.maximum(self.r, 2*self.t-self.r)

    def cdf(self, x):
        p = self.F.prob(x)
        return np.minimum(self.rho*p, 1-(1-p)/self.rho)

    def area(self, x):
        a = self.F.integral(np.minimum(x, self.switch))
        b = self.F.integral(x)
        return self.rho*a+(b-a)/self.rho+(1-1/self.rho)*np.maximum(0, x-self.switch)

    def quantile(self, level):
        return self.F.quantile(np.maximum(level/self.rho, 1-self.rho*(1-level)).clip(0, 1))

    def action(self, multiplier, protect=False):
        """Minimize the worst excess risk with weight 1+multiplier on Y>=T."""
        k = self.F.vector(multiplier)
        if (k < 0).any():
            raise ValueError("Non-negative multiplier required")
        h = .5*(1+k*self.mass)
        q = np.where(h <= self.cut, h, self.cut+(h-self.cut)/(1+k))
        a = self.quantile(q).clip(self.r, self.cap)
        return preserve_alert(self.r, a) if protect else a

    def costs(self, a):
        """Least-favorable changes to MAE and *unnormalized* upper-tail loss."""
        a = self.F.vector(a)
        if np.any((a < self.r) | (a > self.cap)):
            raise ValueError("Decision outside the dominance interval")
        z = self.area(a)
        bulk = 2*(z-self.ur)-(a-self.r)
        below_a = np.where(a > self.t, z-self.ut-self.cut*(a-self.t), 0.)
        high = np.where(self.r >= self.t, 0., 2*below_a-self.mass*(a-self.r))
        return bulk, high
