"""P165–166. The same weighted group draws feed the correction and its controls."""
import numpy as np

from experiments.assignment import lookup, schedule, path
from experiments.assignment_gains import gain
from experiments.excess_core import panels, strata
from experiments.excess import estimates, protected, squared, stratified
from experiments.exchange_numeric import posterior
from experiments.menu_sampling import representatives
from experiments.projection import UniformBins


RULES = ("main", "supplied", "initial", "average", "excess", "one", "naive",
         "half", "double", "clip", "safe", "raw", "origin", "spread",
         "latin", "latin_raw", "latin_empirical", "assignment", "assignment_limit")


def marked(law, q, y, w, t, seed, length=64):
    """Uniform observed position on a P159 path under the supplied compatibility."""
    j = np.random.default_rng([*seed, 1]).integers(length)
    pairings, uniforms = schedule(len(y), [*seed, 2], length)
    p = law.p+.001/law.k
    labels = lookup(y, law.lower, law.width, law.k)
    cell = int(lookup(t, law.lower, law.width, law.k))
    def run(sl):
        return path(y, labels, w, q, p, t, cell, pairings[sl], uniforms[sl])[0][:, :2]
    before, after = run(slice(j)), run(slice(j, None))
    return np.concatenate((before[:0:-1], after)), j


def one(law, q, y, w, t, seed, full=True, expected=None):
    """One row per distinct group, w summing to the number of groups."""
    n = len(y)
    if expected is None:
        expected = posterior(law, q, t)
    rng = np.random.default_rng([*seed, 0])
    x = panels(law, y, w, q, t, rng.random((64, n)), expected=expected)
    result, metrics = estimates(x, full)
    actual = gain(y, w, q, t)
    np.testing.assert_allclose(x.gains[0], actual, atol=1.e-11, rtol=1.e-11)
    if full:
        latin = panels(law, y, w, q, t, strata(law, y, 65, [*seed, 3]), expected=expected)
        z, gap, steps = stratified(latin)
        result.update(z)
        series, j = marked(law, q, y, w, t, seed)
        np.testing.assert_allclose(series[j], actual, atol=1.e-11, rtol=1.e-11)
        avg = series.mean(0)
        r = np.sqrt(squared(series-avg).mean(0))
        guard, loss, count = protected(series, r, j)
        result.update(assignment=avg, assignment_limit=guard)
        metrics.update(gap=max(metrics["gap"], gap, loss),
                       iterations=max(metrics["iterations"], steps, count),
                       assignment_spread=r,
                       latin_error=squared(z["latin"]-x.mean),
                       simulation_error=squared(result["average"]-x.mean))
    info = dict(groups=n, high_groups=int((y >= t).sum()), envelope=x.envelope)
    for key, value in metrics.items():
        if np.ndim(value):
            info["all_"+key], info["high_"+key] = value
        else:
            info[key] = value
    return result, info


def tables(law, actions, y, t, groups, weight, representative_seed, seed, full=True):
    q, y, g, w = [np.asarray(v) for v in (actions, y, groups, weight)]
    n = len(y)
    if (not n or y.shape != (n,) or law.n != n or not np.isfinite(t) or not np.isfinite(y).all()
            or q.ndim != 2 or q.shape[0] != n or q.shape[1] < 2 or not np.isfinite(q).all()
            or g.shape != (n,) or w.shape != (n,) or not np.isfinite(w).all() or (w <= 0.).any()):
        raise ValueError("Unaligned calibration panel")
    direct = gain(y, w, q, t)
    expected = posterior(law, q, t)
    keys = RULES if full else RULES[:2]
    out = {key: np.zeros_like(direct) for key in keys}
    logs = []
    for draw, (idx, mass, _) in enumerate(representatives(g, w, representative_seed)):
        if len(idx) < 2:
            # No supported independent comparison. Retain all observations.
            return {key: direct.copy() for key in keys}, [
                dict(draw=0, records=n, groups=len(idx), singletons=n == len(idx), fallback=True)]
        f = UniformBins(law.p[idx], lower=law.lower, width=law.width)
        pairs, stats = one(f, q[idx], y[idx], mass, t, [*seed, draw], full, expected[idx])
        if set(pairs) != set(keys):
            raise ArithmeticError("Incomplete estimator set")
        for key, value in pairs.items():
            out[key] += value
        logs.append(dict(draw=draw, records=n, singletons=n == len(idx), fallback=False, **stats))
    result = {key: value/len(logs) for key, value in out.items()}
    if len(logs) == 1:
        if full:
            np.testing.assert_allclose(result["initial"], direct, atol=1.e-11, rtol=1.e-11)
        np.testing.assert_allclose(result["supplied"], np.average(expected, axis=0, weights=w),
                                   atol=1.e-11, rtol=1.e-11)
    values = np.array(list(result.values()))
    if not np.isfinite(values).all() or np.any(values[:, :, 0]):
        raise ArithmeticError("Invalid table of reference gains")
    return result, logs
