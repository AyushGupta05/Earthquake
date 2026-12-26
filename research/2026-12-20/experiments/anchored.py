"""Keep the calibrated sign probability at the reference, stress the excess sizes."""
import numpy as np

from experiments.projection import UniformBins


class Anchored:
    """Relative loss for an upward correction with a conditional upper-residual band.

    This interface only needs the law above r. The distribution below r is
    irrelevant to mean and high-label excess as long as its total mass is fixed.
    """
    def __init__(self, cdf: UniformBins, reference, threshold, below, rho):
        self.F = cdf
        self.r, self.t, self.c, self.rho = map(cdf.vector, (reference,threshold,below,rho))
        if np.any((self.c<=0)|(self.c>=1)|(self.rho<1)):
            raise ValueError("Invalid calibrated mass or uncertainty")
        self.base = cdf.prob(self.r).clip(0.,1.)
        self.q = 1-self.base
        self.live = (self.base>1.e-5)&(self.q>1.e-5)&(self.r<self.t)
        self.denom = self.q.clip(1.e-5,1.)
        self.switch = np.maximum(self.r, cdf.quantile(self.base+self.q/(1+self.rho)))
        self.ur = cdf.integral(self.r)
        self.cut = self.cdf(np.maximum(self.r,self.t))
        self.mass = 1-self.cut
        self.ut = self.area(np.maximum(self.r,self.t))

    @property
    def cap(self):
        return np.where(self.live,2*self.t-self.r,self.r)

    def cdf(self,x):
        x = self.F.vector(x)
        if (x<self.r).any():
            raise ValueError("Only the upper side of the reference is identified")
        p = ((self.F.prob(x)-self.base)/self.denom).clip(0.,1.)
        return self.c+(1-self.c)*np.minimum(self.rho*p,1-(1-p)/self.rho)

    def area(self,x):
        """Integral of the least favorable CDF from r to x >= r."""
        x = self.F.vector(x)
        if (x<self.r).any():
            raise ValueError("Bad integration endpoint")
        m = np.minimum(x,self.switch)
        left = self.F.integral(m)-self.ur-self.base*(m-self.r)
        total = self.F.integral(x)-self.ur-self.base*(x-self.r)
        v = (self.rho*left+(total-left)/self.rho)/self.denom
        return self.c*(x-self.r)+(1-self.c)*(v+(1-1/self.rho)*(x-m))

    def action(self,multiplier):
        k = self.F.vector(multiplier)
        if (k<0).any():
            raise ValueError("Invalid multiplier")
        b = .5*(1+k*self.mass)
        level = np.where(b<=self.cut,b,self.cut+(b-self.cut)/(1+k))
        h = ((level-self.c)/(1-self.c)).clip(0.,1.)
        v = np.maximum(h/self.rho,1-self.rho*(1-h)).clip(0.,1.)
        z = (self.base+self.q*v).clip(0.,1.)
        point = self.F.quantile(z).clip(self.r,self.cap)
        return np.where(level<=self.c,self.r,point)

    def costs(self,a):
        a = self.F.vector(a)
        if ((a<self.r)|(a>self.cap)).any():
            raise ValueError("Outside feasible interval")
        z = self.area(a)
        c = 2*z-(a-self.r)
        h = -self.mass*(a-self.r)+2*np.where(a>self.t,z-self.ut-self.cut*(a-self.t),0.)
        return c,np.where(self.live,h,0.)
