"""P78. Apply a fixed time multiplier to a single station estimate."""
import numpy as np

from experiments.compact import preserve
from experiments.replay import DURATIONS


def interpolate(a,b,weight):
    if not np.isfinite(weight) or not 0.<=weight<=1.:
        raise ValueError("A scalar interpolation weight is required")
    if weight==1.:
        return b
    if weight==0.:
        return a
    return a+weight*(b-a)


def forecast(anchor,full,seconds):
    if seconds not in DURATIONS or np.shape(anchor)!=np.shape(full) or not (
            np.isfinite(anchor).all() and np.isfinite(full).all()):
        raise ValueError("Supply aligned endpoints from one valid deadline")
    return interpolate(np.asarray(anchor,float),np.asarray(full,float),np.sqrt(seconds/5.))


def controls(t,seconds,anchor,full,tilt,pool,graph,**revised):
    x = [anchor,full,tilt,pool,graph,*revised.values()]
    if (np.ndim(anchor)!=1 or not len(anchor) or any(np.shape(z)!=np.shape(anchor)
            or not np.isfinite(z).all() for z in x) or not np.isfinite(t) or t<=4.):
        raise ValueError("Unaligned comparison inputs")
    main = forecast(anchor,full,seconds)
    return dict(P78=main,anchor=anchor,full=full,half=interpolate(anchor,full,.5),
                linear=interpolate(anchor,full,seconds/5.),
                first=interpolate(anchor,full,.5 if seconds==1 else 1.),
                pool_start=forecast(pool,full,seconds),tilt=forecast(anchor,tilt,seconds),
                graph=forecast(anchor,graph,seconds),alarm=preserve(main,pool,[4.,t]),
                **{"time_"+key:forecast(anchor,z,seconds) for key,z in revised.items()})
