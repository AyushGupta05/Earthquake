"""P157–158. Convert each sequence to a complete collection of score differences."""
import numpy as np

from experiments.edge_oracle import MODES, estimate
from experiments.predictable import permutations, plugin
from experiments.predictable_gains import group_sum

RULES = (*MODES, "first", "half", "plugin", "direct", "supplied")


def gaps(q, w, labels):
    """Largest within-group sum of weighted gaps for each action pair."""
    ids = np.argsort(labels, kind="stable")
    start = np.flatnonzero(np.r_[True, np.diff(labels[ids])!=0])
    i, j = np.triu_indices(q.shape[1], 1)
    cap = np.empty(len(i))
    size = max(1, 524288//len(w))
    z, w = q[ids], w[ids]
    for a in range(0, len(i), size):
        sl = slice(a, a+size)
        widths = np.abs(z[:, i[sl]]-z[:, j[sl]])*w[:, None]
        cap[sl] = np.add.reduceat(widths, start, axis=0).max(0)
    return cap


def gains(expected, actions, y, t, group, weight, seed):
    """Panel estimates in the original gain units. Reuse orders across endpoints."""
    e, q, y, w = (np.asarray(v, float) for v in (expected, actions, y, weight))
    label = np.asarray(group)
    n = len(y)
    if (not n or y.shape!=(n,) or w.shape!=(n,) or label.shape!=(n,)
            or q.ndim!=2 or q.shape[0]!=n or q.shape[1]<2 or e.shape!=(n,2,q.shape[1])
            or e[:,:,0].any() or not np.isfinite(e).all() or not np.isfinite(q).all()
            or not np.isfinite([y,w,label]).all() or (w<=0.).any()
            or not np.isfinite(t) or np.ptp(q,axis=1).max()>10.11):
        raise ValueError("Invalid actions, weights, labels or expectations")
    groups, labels = np.unique(label, return_inverse=True)
    k = len(groups)
    order = permutations(k, seed)
    w = w/w.sum()*k
    cap = 10.11*group_sum(w, labels).max()
    local = gaps(q, w, labels)
    err = np.abs(q-y[:,None])
    benefit = err[:,[0]]-err
    scores = {name: np.empty((2,q.shape[1])) for name in RULES}
    logs = []
    for r, endpoint in enumerate(("all","high")):
        realized = benefit if r==0 else benefit*(y>=t)[:,None]
        a = group_sum(w[:,None]*realized, labels)
        h = group_sum(w[:,None]*e[:,r], labels)
        z, report = estimate(a,h,order,cap,local)
        t0 = plugin(a,a-h)
        z["plugin"] = (1.-t0)*z["direct"] + t0*z["supplied"]
        z["half"] = .5*(z["direct"]+z["supplied"])
        for key in scores:
            scores[key][r] = z[key]
        logs.extend(dict(endpoint=endpoint, plugin=t0, **row) for row in report)
    return scores, logs
