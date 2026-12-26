"""P153. Estimate a vector mean with a predictable correction to a supplied model.

All rows already contain their contribution to the weighted mean. Design,
order, variance bounds and the conditional model must be fixed without the
outcomes. Groups may contain arbitrarily dependent measurements.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

LOG2 = np.log(2.)
NAMES = ("main", "norm", "switch", "quarter", "root", "first", "terminal",
         "half", "constant", "plugin", "direct", "model")


def norms(z):
    return np.sqrt(np.einsum("...j,...j->...", z, z))


def log_cosh(x):
    return np.logaddexp(x, -x) - LOG2


def boundary(total, bound, tau):
    """Maximum distance to the observed mean for the forecast correction."""
    if total == 0.:
        return 0.
    x = np.log(8.) - np.log(tau)
    return np.sqrt(2.*total*x) + bound*(1.+x/3.)


def log_process(radius, variance, total, bound, tau, other=None):
    """Log of mixture wealth. Each path is a row, including the initial time."""
    x = np.log(8.) - np.log(tau)
    z = np.sqrt(total / (2.*x))
    rate = 1. / (z + bound/3.)
    # Compute the Bernstein penalty without subtracting nearly equal numbers.
    penalty = (x*z*rate)*(variance/total)
    wealth = log_cosh(radius*rate) - penalty
    if other is not None:
        wealth = np.logaddexp(wealth, other) - LOG2
    initial = np.zeros((len(wealth), 1))
    return np.column_stack((initial, wealth))


def predictable(log_wealth, tau, switch=False):
    """Weights in arrival order and, for diagnosis only, the after-sample weight."""
    largest = np.maximum.accumulate(log_wealth, axis=1)
    if switch:
        weights = (largest >= -np.log(tau)).astype(float)
    else:
        weights = np.exp(np.minimum(0., largest + np.log(tau) - LOG2))
    return weights[:, :-1], weights[:, -1]


@dataclass
class Paths:
    steps: dict
    terminal: np.ndarray
    peak: np.ndarray
    radius: np.ndarray


def paths(x, v, bound, log_factors, tau):
    """Batched paths for a common fixed group design, in possibly different orders.

    x has shape (orders, groups, coordinates). v contains the corresponding
    conditional variance bounds. log_factors contains log group multipliers
    for auxiliary test processes with equal initial shares. For no extra
    evidence, pass None to put all initial wealth into the norm process.
    """
    x, v = np.asarray(x, float), np.asarray(v, float)
    if (x.ndim != 3 or min(x.shape) < 1 or v.shape != x.shape[:2]
            or not 0. < tau <= 1. or not 0. <= bound < np.inf
            or not np.isfinite(v).all() or (v < 0.).any() or not np.isfinite(x).all()):
        raise ValueError("Invalid paths or bounds")
    length = norms(x)
    if length.max() > bound*(1.+1.e-10)+1.e-12:
        raise ValueError("The proposed increment bound was exceeded")
    total = v[0].sum()
    if not np.isfinite(total) or not np.allclose(v.sum(1), total, atol=0., rtol=1.e-10):
        raise ValueError("Use the same total variance bound in each path")
    other = None
    if log_factors is not None:
        logs = np.asarray(log_factors, float)
        if (logs.ndim != 3 or logs.shape[:2] != x.shape[:2] or not logs.shape[-1]
                or not np.isfinite(logs).all()):
            raise ValueError("Invalid auxiliary tests")
        other = logsumexp(logs.cumsum(1), axis=2) - np.log(logs.shape[2])
    summed = x.cumsum(1)
    radius = norms(summed)
    steps = {}
    if not total:
        # X must vanish under the supplied model. Use every observation
        # even for outcomes outside its support.
        for key in NAMES[:5]:
            steps[key] = np.ones_like(v)
        return Paths(steps, np.ones(len(v)), np.zeros(len(v)), radius)
    cumulative = v.cumsum(1)
    for key, budget in (("main", tau), ("norm", tau), ("quarter", .25),
                        ("root", np.sqrt(tau))):
        process = log_process(radius, cumulative, total, bound, budget,
                              None if key == "norm" else other)
        if not np.isfinite(process).all():
            raise ArithmeticError("Nonfinite log wealth")
        weights, last = predictable(process, budget)
        steps[key] = weights
        if key == "main":
            steps["switch"] = predictable(process, tau, True)[0]
            terminal = last
            peak = process.max(1)
    return Paths(steps, terminal, peak, radius)


def plugin(y, x):
    """Plug-in coefficient of the supplied model in a blend with observations."""
    n = len(x)
    s = x.sum(0)
    if n < 2 or not s.any():
        return 0.
    num = np.einsum("ij,ij->", y-y.mean(0), x-s/n)
    return float(np.clip(n*num / ((n-1)*np.dot(s, s)), 0., 1.))


def permutations(n, seed, count=16):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n) for _ in range(count)])


def estimate(observed, model, variance, bound, factors, order):
    """Average independent-order realizations, keeping the first for comparison."""
    y, h, v = (np.asarray(a, float) for a in (observed, model, variance))
    ix = np.asarray(order)
    n = len(y)
    if (y.ndim != 2 or not n or h.shape != y.shape or v.shape != (n,)
            or ix.ndim != 2 or not len(ix) or ix.shape[1] != n or ix.dtype.kind not in "iu"
            or not (np.sort(ix, axis=1) == np.arange(n)).all()):
        raise ValueError("Expected one row per group, then permutations of those rows")
    if factors is not None:
        factors = np.asarray(factors, float)
        if factors.ndim != 2 or factors.shape[0] != n:
            raise ValueError("Expected one factor vector per group")
    x = y-h
    tau = 1./n
    direct, model = y.sum(0), h.sum(0)
    blend = plugin(y, x)
    est = dict(direct=direct, model=model, half=(direct+model)*.5,
               constant=model+(direct-model)*np.sqrt(tau),
               plugin=(1.-blend)*direct+blend*model)
    controls = ("main", "norm", "switch", "quarter", "root")
    weights = {key: np.zeros(n) for key in controls}
    last = []
    peak = []
    error = 0.
    step = max(1, 65536//n)
    for j in range(0, len(ix), step):
        rows = ix[j:j+step]
        data = x[rows]
        state = paths(data, v[rows], bound,
                      None if factors is None else factors[rows], tau)
        last.extend(state.terminal)
        peak.extend(state.peak)
        for key in controls:
            a = state.steps[key]
            extra = np.einsum("ij,ijk->ik", a, data)
            if key == "main" and not j:
                est["first"] = model + extra[0]
            level = {"root": np.sqrt(tau), "quarter": .25}.get(key, tau)
            gap = norms(direct-model-extra) - boundary(v.sum(), bound, level)
            error = max(error, float(gap.max()))
            weights[key] += np.bincount(rows.ravel(), a.ravel(), minlength=n)
    if error > 2.e-9*max(1., float(norms(direct))):
        raise ArithmeticError("Deterministic radius exceeded")
    for key, values in weights.items():
        est[key] = model + np.einsum("i,ij->j", values/len(ix), x)
    est["terminal"] = model + np.mean(last)*(direct-model)
    if set(est) != set(NAMES) or not np.isfinite(list(est.values())).all():
        raise ArithmeticError("Incomplete or nonfinite estimates")
    stats = dict(groups=n, variance=v.sum(), bound=bound, limit=boundary(v.sum(), bound, tau),
                 excess=error, log_peak=np.mean(peak), final_weight=np.mean(last),
                 activated=np.mean(np.asarray(last) == 1.), coefficient=blend,
                 discrepancy=norms(direct-model), movement=norms(est["main"]-model),
                 **{key+"_weight": a.mean()/len(ix) for key, a in weights.items()})
    return est, stats
