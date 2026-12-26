"""P103. Select a threshold allowance subject to an aggregate MAE constraint."""
import numpy as np

from experiments.continuum import Profile
from experiments.exposure_policy import support
from experiments.miss_budget import train
from experiments.scale_coverage import train as interval
from experiments.scale_fit import upper


GRID = (0., .001, .0025, .005, .01, .025, .05, .1)
MODES = {"P103": (False, .05, "all"), "locked": (True, .05, "all"),
         "row": (False, .05, "row"), "charge": (False, .1, "all")}


def measure(r, x, y, w, size, eps, kind):
    """Normalized by the original mass, with smallest size multiplier set to one."""
    levels, inv = np.unique(size, return_inverse=True)
    move = x-r
    delta = (1.-eps)*(abs(x-y)-abs(r-y))+eps*move
    cost = np.bincount(inv, weights=w*delta, minlength=len(levels))
    maximum, _ = support(levels, cost, kind)
    return float(maximum/w.sum()), float(np.sum(w*move)/w.sum())


def direct(r, x, y, w, size, eps, eta, kind, batch=2048):
    """Check all threshold intervals independently of the expiration implementation."""
    r, x, y, w, size = [np.asarray(a, float) for a in (r, x, y, w, size)]
    if (r.ndim != 1 or not len(r) or any(a.shape != r.shape for a in (x, y, w, size))
            or not np.isfinite([r, x, y, w, size]).all() or (x < r).any() or batch < 1
            or (w < 0.).any() or not 0. < w.sum() < np.inf or (size < 1).any()
            or (np.floor(size) != size).any() or not 0. <= eps < .5 or not 0. <= eta < np.inf
            or kind not in ("all", "endpoints", "row")):
        raise ValueError("Invalid threshold audit")
    w = w/w.sum()
    levels, pos = np.unique(size, return_inverse=True)
    # Each row contributes a harmful top segment, a helpful lower
    # segment and a credit that also applies when the move is zero.
    middle = np.clip(y, r, x)
    z, ix = np.unique(np.r_[r, middle, x, np.maximum(r, y)], return_inverse=True)
    gain, credit = -(1.-2.*eps)*w, eta*(1.-eps)*w
    delta = np.r_[gain-credit, w-gain, -w, credit]
    order = np.argsort(ix, kind="stable")
    indices, ids, adds = ix[order], np.tile(pos, 4)[order], delta[order]
    carry = np.zeros(len(levels))
    worst, signed = np.empty(len(z)-1), np.empty(len(z)-1)
    for first in range(0, len(worst), batch):
        stop = min(first+batch, len(worst))
        sl = slice(*np.searchsorted(indices, [first, stop]))
        block = np.zeros((stop-first, len(levels)))
        block[0] = carry
        np.add.at(block, (indices[sl]-first, ids[sl]), adds[sl])
        np.cumsum(block, axis=0, out=block)
        carry = block[-1].copy()
        if kind == "all":
            col = block[:, -1]
            for j in range(len(levels)-2, -1, -1):
                col = block[:, j]+np.maximum(col, col*(levels[j]/levels[j+1]))
            worst[first:stop] = col
        else:
            worst[first:stop], _ = support(levels, block, kind)
        signed[first:stop] = block.sum(1)
    widths = np.diff(z)
    base = np.sum(w*((1.-eps)*(abs(x-y)-abs(r-y)-eta*np.maximum(0., y-r))+eps*(x-r)))
    gap = float(abs(np.sum(signed*widths)-base))
    if not np.isfinite(worst).all() or not np.isfinite(gap) or gap > 1.e-10:
        raise ArithmeticError("Threshold charges disagree with integrated cost")
    bad = worst > 1.e-11
    return dict(peak=float(worst.max(initial=0.)), count=int(bad.sum()),
                visible=int((bad & (widths > 1.e-11)).sum()), span=float(widths[bad].sum()),
                positive=float(np.sum(widths*np.maximum(0., worst))), gap=gap)


def choose(costs):
    if set(costs) != set(GRID) or not all(np.isfinite(v) for v in costs.values()):
        raise ValueError("Supply one finite risk per allowance")
    if costs[0.] > 1.e-11:
        raise ArithmeticError("Zero allowance violates the aggregate risk")
    # The zero case is feasible in real arithmetic, even when a float
    # reconstruction at a tie gives a tiny positive measured charge.
    return max(t for t in GRID if t == 0. or costs[t] <= 0.)


def fit(r, v, y, w, size, t, name):
    locked, eps, kind = MODES[name]
    u = upper(r, v, t, locked)
    path, risks, logs = {}, {}, []
    previous = r
    for eta in GRID:
        rule, report = train(r, u, y, w, size, eta, 1., 2., eps, kind)
        x = rule.predict(r, u)
        if (x < previous-1.e-9).any():
            raise ArithmeticError("Allowance relaxation reduced the feasible frontier")
        risks[eta], movement = measure(r, x, y, w, size, eps, kind)
        path[eta] = rule
        logs.append(dict(method=name, eta=eta, cost=risks[eta], movement=movement, **report))
        previous = x
    level = choose(risks)
    selected = path[level].predict(r, u)
    check = direct(r, selected, y, w, size, eps, level, kind)
    if check["visible"] or check["positive"] > 1.e-10:
        raise ArithmeticError("A fitted allowance fails the threshold charge audit")
    facts = dict(method=name, eps=eps, kind=kind, eta=level, cost=risks[level],
                 changes=int((selected > r).sum()), resets=len(path[level].at), **check)
    return path, facts, logs


def constant(r, v, y, w, size, t):
    u = upper(r, v, t)
    model, _ = interval(r, u, y, w, size, [-1., 10.], 1., 1., .05, "all")
    x = model.predict(r, u)
    frac = float(model.offsets[0])
    np.testing.assert_allclose(x, r+frac*(u-r), rtol=0., atol=1.e-12)
    if measure(r, x, y, w, size, .05, "all")[0] > 1.e-10:
        raise ArithmeticError("Constant reference fails aggregate constraint")
    return frac


def restore(saved, identity):
    if saved["id"] != identity or not 0. <= saved["constant"] <= 1.:
        raise ValueError("Changed panel, seed configuration or constant")
    if set(saved["selections"]) != set(MODES) or set(saved["levels"]) != set(MODES):
        raise ValueError("Wrong allowance methods")
    rules = {k: Profile.restore(s) for k, s in saved["selections"].items()}
    if any(op.cap != 1. or op.lipschitz != 2. or saved["levels"][k] not in GRID
           for k, op in rules.items()):
        raise ValueError("Wrong profile geometry or allowance")
    return rules, saved["constant"]
