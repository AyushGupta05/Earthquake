"""P45. Fixed prestated linear controls for P37 and P43."""
import numpy as np

from experiments.local_direction import snap


def steps(p,direction,grid,peer,supervised,three=False,station=None):
    p,direction,peer,supervised=(np.asarray(z,float) for z in (p,direction,peer,supervised))
    if (p.ndim!=1 or not p.size or grid not in (0,10,100,1000) or
            any(z.shape!=p.shape or not np.isfinite(z).all() for z in (p,direction,peer,supervised))):
        raise ValueError("Malformed site or signal adjustment")
    move=direction-p
    blend=.5*(peer+supervised)
    def forecast(s,a,site):
        return snap(p+s*move+a*site,grid)
    if three:
        return dict(P45_three=forecast(.125,.25,peer),
                    P45_three_quarter=forecast(.25,.25,peer),
                    P45_three_small=forecast(.0625,.25,peer),
                    P45_three_half_site=forecast(.125,.5,peer),
                    P45_three_label=forecast(.125,.25,supervised),
                    P45_three_both=forecast(.125,.25,blend),
                    P45_three_site=forecast(0.,.25,peer),
                    P45_three_cont=p+.125*move+.25*peer)
    out=dict(P45=forecast(.25,.25,supervised),P45_peer=forecast(.25,.25,peer),
             P45_both=forecast(.25,.25,blend),P45_cont=p+.25*move+.25*supervised,
             P45_half_site=forecast(.25,.5,supervised),P45_half=forecast(.5,.5,supervised),
             P45_site=forecast(0.,.25,supervised))
    if station is not None:
        if np.shape(station)!=p.shape or not np.isfinite(station).all():
            raise ValueError("Expected one station correction per input")
        out["P45_station"]=forecast(.25,.25,np.asarray(station,float))
    return out
