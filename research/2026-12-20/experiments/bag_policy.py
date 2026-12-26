"""P127. Learn a 12-number policy using privileged information in training only."""
import numpy as np

from experiments.bag_frontier import Frontier, Order, sample
from experiments.proximal import HIGH, LOW, pairs, vectors
from experiments.scale_fit import upper


ROWS = 4
RANGES = 3
POS = Order(ROWS*RANGES, [(i, i+1) for i in range(ROWS*RANGES) if i % ROWS != ROWS-1])
CHAIN = Order(ROWS, [(i, i+1) for i in range(ROWS-1)])
FLAT = Order(1)
FIT = ("P127", "current", "paired", "unlinked", "ungrouped", "shuffled", "constant", "chain")
ALL = (*FIT, "accuracy", "half", "whole")


def inputs(r, v, t):
    r, v = pairs(r, v)
    u = upper(r, np.clip(v+(v-r), LOW, HIGH), t, True)
    levels = np.searchsorted([t-3., t-2., t-1.], r, side="right")
    widths = np.searchsorted([.05, .25], v-r, side="right")
    return r, u, levels+ROWS*widths


def teacher(p, r, u, t):
    p, r, u = vectors(p, r, u)
    absolute = np.searchsorted([t-3., t-2., t-1., t], p, side="right")
    relative = (p >= r).astype(int)+(p >= .5*(r+u))+(p >= u)
    return 4*absolute+relative


def validate(tables):
    if set(tables) != set(ALL):
        raise ValueError("Unexpected profile keys")
    matrix = {name: POS.check(g) for name, g in tables.items()}
    if not np.all(matrix["half"] == .5) or not np.all(matrix["whole"] == 1.):
        raise ValueError("Changed fixed fraction")
    if (np.ptp(matrix["constant"]) > 0. or
            not np.array_equal(matrix["chain"], np.tile(matrix["chain"][:ROWS], RANGES))):
        raise ValueError("Wrong one-dimensional control")
    return matrix


def predict(r, v, t, tables):
    """No teacher values, other deadlines or labels are available."""
    r, u, level = inputs(r, v, t)
    out = {name: np.clip(r+g[level]*(u-r), r, u) for name, g in validate(tables).items()}
    out.update(half=.5*(r+u), whole=u)
    for x in out.values():
        if (not np.isfinite(x).all() or (x < r).any() or (x > u).any() or
                any(np.any((x >= z) != (r >= z)) for z in (3.95, 4., t-.05, t))):
            raise ArithmeticError("Prediction violates its locked segment")
    return out


def calibrate(cell, future, current, mixed, mass, b, high):
    """The grouped optimization is shared with the nonseismic test harness."""
    single = np.zeros_like(cell)
    variants = {
        "P127": (POS, cell, future, .5),
        "current": (POS, cell, current, .5),
        "paired": (POS, cell, future, 0.),
        "unlinked": (POS, cell, future, 1.),
        "ungrouped": (POS, cell, single, .5),
        "shuffled": (POS, cell, mixed, .5),
        "constant": (FLAT, single, future, .5),
        "chain": (CHAIN, cell % ROWS, future, .5),
    }
    out = dict(half=np.full(POS.n, .5), whole=np.ones(POS.n))
    logs = []
    for name in FIT:
        order, z, k, uncertainty = variants[name]
        info = dict(method=name, active=len(mass), groups=len(np.unique(k)),
                    mass=float(mass.sum()), high_mass=float(mass[high].sum()))
        if not len(mass):
            out[name] = np.zeros(POS.n)
            if name == "P127":
                out["accuracy"] = out[name].copy()
            logs.append(dict(**info, status="empty", lower=0., upper=1.))
            continue
        frontier = Frontier(order, z, k, mass, b, high, uncertainty)
        ans = frontier.fit()
        if ans.status == "fit" and ans.upper-ans.lower > 1.e-6:
            raise ArithmeticError("Unresolved fraction bracket")
        q = ans.point
        out[name] = np.tile(q.g, POS.n//order.n)
        if name == "P127":
            out["accuracy"] = ans.accuracy.g
            primary = q
        audit = {}
        if name == "ungrouped":
            old = frontier.value(primary.g)
            diff = (primary.ordinary-old.ordinary, primary.high-old.high)
            if min(diff) < -1.e-10:
                raise ArithmeticError("Refining a group hurt a fixed policy")
            audit = dict(ordinary_value=diff[0], high_value=diff[1])
        logs.append(dict(**info, status=ans.status, lower=ans.lower, upper=ans.upper,
                         ordinary=q.ordinary, high=q.high, optimum=ans.accuracy.ordinary,
                         possible=frontier.maximum, steps=ans.iterations,
                         changes=len(np.unique(q.g)), **audit))
    return validate(out), logs


def train(r, v, p, p5, y, w, t, seed):
    r, u, cells = inputs(r, v, t)
    p, p5, _ = vectors(p, p5, r)
    active, mass, b, high = sample(r, u, y, t, w)
    a, end = r[active], u[active]
    future = teacher(p5[active], a, end, t)
    present = teacher(p[active], a, end, t)
    shuffled = teacher(np.random.default_rng(seed).permutation(p5[active]), a, end, t)
    return calibrate(cells[active], future, present, shuffled, mass, b, high)
