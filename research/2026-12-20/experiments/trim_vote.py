"""P137. Place a floor on P58's coefficient using linked calibration paths."""
from __future__ import annotations

import numpy as np

from experiments.trim_proxy import profile
from experiments.useful_vote import movement, share


def fit(y,w,p,e,t,sequence,c):
    """All labels belong to calibration. Grouped cases are secondary diagnostics."""
    y,w,p,e = (np.asarray(x,float) for x in (y,w,p,e))
    sequence = np.asarray(sequence)
    good,amount = movement(y,w,p,e,t)
    if (p.shape[1]!=3 or sequence.shape!=y.shape or not 0.<=c<=1.):
        raise ValueError("Expect three deadlines, one group per trace and connectivity in [0,1]")
    high = y>=t
    audit = profile(p[high],e[high],w[high],t,sequence[high])
    den, num = float(amount.sum()),float(good.sum())
    np.testing.assert_allclose(audit["disagreement"],den,atol=1.e-10,rtol=1.e-12)
    h = num/den if den else 0.
    g = float(share(num,den))
    b = min(1.,max(0.,audit["path"]))
    d = max(0.,1.-2.*h)**2 if den else 0.
    flip = float(share(max(num,den-num),den)) if den else 0.
    # Each tuple contains the tilt fraction followed by the site multiplier.
    decisions = dict(P58=(g,0.),P66=(max(g,c*c),c),
                     P137=(max(g,b*b),0.),P137_site=(max(g,c*c,b*b),c),
                     anchor=(0.,0.),tilt=(1.,0.),half=(.5,0.),three_quarters=(.75,0.),
                     reflected=(flip,0.),floor_half=(max(.5,g),0.),
                     floor_sign=(max(d,g),0.),floor_linear=(max(b,g),0.),
                     site_half=(max(.5,g,c*c),c),site_sign=(max(d,g,c*c),c))
    for key in ("mean","level","separate","sequence"):
        decisions["floor_"+key] = (max(g,min(1.,audit[key])**2),0.)
    stats = dict(high=int(high.sum()),high_sequences=len(np.unique(sequence[high])),
                 g=g,h=h,c=float(c),**audit)
    return decisions,stats


def apply(u,v,offset,decision):
    """Same scalar at each deadline. No cross-time arithmetic on evaluation records."""
    u,v,offset = (np.asarray(x,float) for x in (u,v,offset))
    g,c = decision
    if (not u.size or u.shape!=v.shape or offset.shape!=u.shape or
            not 0.<=g<=1. or not 0.<=c<=1. or
            not all(np.isfinite(x).all() for x in (u,v,offset))):
        raise ValueError("Malformed endpoint, site or scalar")
    if g==1. and c==0.:
        return v.copy()
    return u+g*(v-u)+c*offset


def offsets(compact,sites):
    columns = []
    for sec in ("1","3","5"):
        meta = compact["seconds"][sec]
        mapping = dict(zip(meta["sites"],meta["moves"],strict=True))
        if len(mapping)!=len(meta["sites"]):
            raise ValueError("Repeated site")
        columns.append([mapping.get(site,0.) for site in sites])
    return np.column_stack(columns)
