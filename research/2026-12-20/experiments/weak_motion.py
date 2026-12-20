"""A common part of velocity and acceleration observations on a finite prefix."""
from functools import lru_cache

import numpy as np

RATE = 100.
LEVELS = (1,2,4,8,16,32)
SHAPE = ("log_velocity","peak","center","spread","log_last_first",
         "minor_mass","major_mass","vertical_free_linearity") + tuple(
               f"second_{h}" for h in LEVELS) + tuple(f"fifth_{i}" for i in range(5))
NAMES = SHAPE+("lost","nyquist","acceleration")
METRICS = ("aligned","signed","log_gap","signed_gap")
TRANSFORMS = ("raw","integral","detrended","difference")


@lru_cache(maxsize=64)
def trend(n):
    t = np.arange(n,dtype=float)
    t -= t.mean()
    return t/np.linalg.norm(t)


def detrend(x):
    t = trend(x.shape[2])
    d = x-x.mean(axis=2,keepdims=True)
    slope = np.einsum("nck,k->nc",d,t)
    return d-slope[:,:,None]*t


def integrate(a):
    out = np.zeros(a.shape,float)
    out[:,:,1:] = np.cumsum(a[:,:,1:]+a[:,:,:-1],axis=2)/(2.*RATE)
    return out


def velocity(x,acc):
    # The output is independent of an affine drift in velocity, of an
    # accelerometer offset and of an alternating sequence in acceleration.
    x = np.asarray(x,float)
    acc = np.asarray(acc)
    if (x.ndim!=3 or not len(x) or x.shape[1]!=3 or x.shape[2]<3
            or not np.isfinite(x).all() or acc.shape!=(len(x),) or acc.dtype!=bool):
        raise ValueError("Need finite three-component signals and a unit for each")
    y = x-x.mean(2,keepdims=True)
    if acc.any():
        y[acc] = integrate(y[acc])
    v = detrend(y)
    # Remove numerical remnants of an exactly unobservable linear signal.
    peak = np.max(abs(v),axis=(1,2))
    v[peak<=1.e-12*np.max(abs(y),axis=(1,2))] = 0.
    return v


def second(v,h=1):
    if not isinstance(h,int) or h<1 or 2*h>=v.shape[-1]:
        raise ValueError("Invalid increment")
    return v[:,:,2*h:]+v[:,:,:-2*h]-2.*v[:,:,h:-h]


def energy(x):
    return np.einsum("nck,nck->n",x,x)/(3*x.shape[2])


def describe(x,acc):
    x = np.asarray(x,float)
    acc = np.asarray(acc)
    v = velocity(x,acc)
    n = x.shape[2]
    if n not in (100,300,500):
        raise ValueError("Use a 1, 3, or 5 second prefix")
    e = energy(v)
    valid = e>1.e-30
    scale = np.where(valid,e,1.)
    w = v/np.sqrt(scale[:,None,None])
    env = np.einsum("nck,nck->nk",w,w)/3.
    clock = (np.arange(n)+.5)/n
    mu = np.mean(env*clock,axis=1)
    spread = np.sqrt(np.maximum(0.,np.mean(env*clock**2,axis=1)-mu**2))
    block = env.reshape(len(x),5,-1).mean(2)
    gram = np.einsum("nck,ndk->ncd",w,w)/(3.*n)
    eig = np.linalg.eigvalsh(gram).clip(0.,1.)
    def log(z):
        return .5*np.log10(np.maximum(z,1.e-16))
    features = np.column_stack((
        .5*np.log10(scale),log(env.max(1)),mu,spread,log(block[:,-1])-log(block[:,0]),
        eig[:,0],eig[:,2],eig[:,2]-eig[:,1],*[log(energy(second(w,h))) for h in LEVELS],
        log(block)))
    features[~valid] = 0.
    features[~valid,0] = -15.
    # Sensor-specific diagnostic channels. For the acceleration mapping the
    # two missing subspace directions are DC and the Nyquist bin.
    dc = np.mean(x,2)
    ny = (np.mean(x[:,:,::2],2)-np.mean(x[:,:,1::2],2))*.5
    slope = np.einsum("nck,k->nc",x,trend(n))/np.sqrt(n)
    orig = np.maximum(energy(x),1.e-30)
    alias = np.mean(ny**2,1)/orig
    lost = (np.mean(dc**2,1)/orig+
            np.where(acc,alias,np.mean(slope**2,1)/orig))
    values = np.column_stack((features,lost.clip(0.,1.),alias.clip(0.,1.),acc))
    if values.shape!=(len(x),len(NAMES)) or not np.isfinite(values).all():
        raise ArithmeticError("Invalid common-motion descriptors")
    return values


def similarity(x,y):
    """Orthogonal Procrustes affinity and direct correlation for paired waveforms."""
    if (x.shape!=y.shape or x.ndim!=3 or x.shape[1]!=3 or not x.shape[2]
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Mismatched motion pairs")
    a,b = np.sqrt(energy(x)),np.sqrt(energy(y))
    take = (a>1.e-15)&(b>1.e-15)
    out = np.full((len(a),len(METRICS)),np.nan)
    if take.any():
        cross = np.einsum("nck,ndk->ncd",x[take],y[take])/(3*x.shape[2])
        gram = cross/(a[take]*b[take])[:,None,None]
        aligned = np.linalg.svd(gram,compute_uv=False).sum(1)
        corr = np.trace(gram,axis1=1,axis2=2)
        gap = np.log10(a[take]/b[take])
        if (aligned>1.+1.e-8).any() or (abs(corr)>aligned+1.e-8).any():
            raise ArithmeticError("Nonphysical similarity")
        out[take] = np.column_stack((aligned.clip(0.,1.),corr.clip(-1.,1.),abs(gap),gap))
    return out


def paired(a,v,offset):
    """Positive offset indicates that the accelerometer's first sample is later."""
    if (a.ndim!=3 or a.shape!=v.shape or not isinstance(offset,(int,np.integer))
            or abs(offset)>5 or a.shape[2]-abs(offset)<5):
        raise ValueError("Check alignment and prefix")
    n = a.shape[2]-abs(offset)
    start_a,start_v = max(-offset,0),max(offset,0)
    a = a[:,:,start_a:start_a+n].astype(float)
    v = v[:,:,start_v:start_v+n].astype(float)
    raw = similarity(a-a.mean(2,keepdims=True),v-v.mean(2,keepdims=True))
    x = integrate(a)
    direct = similarity(x-x.mean(2,keepdims=True),v-v.mean(2,keepdims=True))
    av = velocity(a,np.ones(len(a),bool))
    vv = velocity(v,np.zeros(len(v),bool))
    return np.stack((raw,direct,similarity(av,vv),similarity(second(av),second(vv))),axis=1)
