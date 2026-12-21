"""P73. Ordered forecasts with a fixed finite code for continuous label prices."""
from dataclasses import dataclass

import numpy as np

from experiments.cut_gates import pairs
from experiments.price_core import array
from experiments.uncross import check


@dataclass(frozen=True)
class Prices:
    """Column j pays 2**(j*ramp(y)), with j starting at zero."""
    low: float
    high: float
    count: int = 9

    def __post_init__(self):
        if (not isinstance(self.count,int) or not 1<=self.count<=64
                or not np.isfinite([self.low,self.high,self.high-self.low]).all()
                or self.high<=self.low):
            raise ValueError("Use finite, strictly increasing ramp endpoints and 1 to 64 prices")

    def ramp(self,y):
        return np.clip((array(y)-self.low)/(self.high-self.low),0.,1.)

    def __call__(self,y):
        if np.ndim(y)!=1:
            raise ValueError("Supply one label per row")
        return np.exp2(self.ramp(y)[:,None]*np.arange(self.count))

    def integral(self,b,a,d,k):
        """Integrate min(1,2**(d*ramp(z)-k)) for 0 <= k <= d."""
        stop = self.low+(self.high-self.low)*(k/d)
        before = np.minimum(a,self.low)-np.minimum(b,self.low)
        after = np.maximum(a,stop)-np.maximum(b,stop)
        hi = np.clip(a,self.low,stop)
        lo = np.clip(b,self.low,stop)
        rate = (d*np.log(2.))/(self.high-self.low)
        between = np.exp(np.minimum(0.,rate*(hi-self.low)-k*np.log(2.)))
        between *= -np.expm1(-rate*(hi-lo))/rate
        return before*np.exp2(-float(k))+between+after

    def split(self,b,a,d,word):
        # 0 and 1 denote the two extreme choices. Internal words are 2,3,...
        if word==0:
            return b,b
        if word==1:
            return a,a
        s = 2*(int(word)-2)
        cap = min(d,s+2)
        u = self.integral(b,a,d,cap)
        reflect = Prices(-self.high,-self.low,self.count)
        v = reflect.integral(-a,-b,d,d-s)
        left,right = np.clip(a-u,b,a),np.clip(b+v,b,a)
        if np.any(left-right>1.e-10):
            raise ArithmeticError("Integral failed to order the actions")
        return np.minimum(left,right),right


def alphabet(gap):
    return 2+(gap+1)//2


def encode(d,delta,price,ramp):
    """Signed saving for moving b up to a under the different intermediate prices."""
    move = delta*price
    if (not np.isfinite(move).all()
            or not np.isfinite(np.abs(move).sum()*np.exp2(float(d)))):
        raise ArithmeticError("Nonfinite aggregate risk")
    if move.sum()<=0.:
        return 0
    if (move*np.exp2(d*ramp)).sum()>=0.:
        return 1
    for k in range(2,d,2):
        if (move*np.exp2(np.minimum(d*ramp,k))).sum()<=0.:
            return 1+k//2
    return alphabet(d)-1


class Decoder:
    """Carry just the price rule and one small integer per comparison."""
    def __init__(self,prices,words,spec="gap"):
        self.prices = prices
        self.order = pairs(prices.count,spec)
        self.limits = alphabet(self.order[:,1]-self.order[:,0])
        v = np.array(words,copy=True)
        if (v.shape!=self.limits.shape or (v.size and v.dtype.kind not in "iu")
                or (v<0).any() or (v>=self.limits).any()):
            raise ValueError("Invalid finite code")
        self.words = v.astype(np.uint8)

    def predict(self,x,stats=False):
        z = array(x).copy()
        if z.ndim!=2 or z.shape[1]!=self.prices.count:
            raise ValueError("Incompatible forecast matrix")
        changed,distinct = 0,0
        for (i,j),code in zip(self.order,self.words):
            a,b = z[:,i],z[:,j]
            use = a>b
            if not use.any():
                continue
            left,right = self.prices.split(b[use],a[use],int(j-i),code)
            if stats:
                changed += int(use.sum())
                distinct += int((right-left>1.e-9).sum())
            a[use],b[use] = left,right
        z = check(0,z)
        if stats:
            return z,dict(moves=changed,separate=distinct)
        return z


def fit(x,y,prices,mass=None,spec="gap"):
    z,y = array(x).copy(),array(y)
    if z.ndim!=2 or z.shape!=(len(z),prices.count) or y.shape!=(len(z),):
        raise ValueError("One forecast per label and price required")
    m = np.ones_like(y) if mass is None else array(mass)
    if m.shape!=y.shape or m.min()<0 or m.max()<=0. or not np.isfinite(m.sum()):
        raise ValueError("Invalid calibration weights")
    w = prices(y)*(m/m.sum())[:,None]
    ramp = prices.ramp(y)
    words = []
    for i,j in pairs(prices.count,spec):
        a,b = z[:,i],z[:,j]
        use = a>b
        if not use.any():
            words.append(0)
            continue
        hi,lo,target = a[use],b[use],y[use]
        d = int(j-i)
        code = encode(d,np.abs(lo-target)-np.abs(hi-target),w[use,i],ramp[use])
        words.append(code)
        a[use],b[use] = prices.split(lo,hi,d,code)
    check(0,z)
    return Decoder(prices,words,spec)


def isotonic(x):
    """Unweighted least squares projection using the max-min formula."""
    x = array(x)
    if x.ndim!=2:
        raise ValueError("Expected a forecast matrix")
    n,d = x.shape
    s = np.column_stack([np.zeros(n),np.cumsum(x,axis=1)])
    out = np.full_like(x,-np.inf)
    for start in range(d):
        means = (s[:,start+1:]-s[:,[start]])/np.arange(1,d-start+1)
        lo = np.minimum.accumulate(means[:,::-1],axis=1)[:,::-1]
        out[:,start:] = np.maximum(out[:,start:],lo)
    return check(0,out)
