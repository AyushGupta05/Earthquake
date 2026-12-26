"""P164. Recenter a nonlinear correction with simulations from the same model."""
import numpy as np

from experiments.origin import adjust


def centered(v):
    return v-v.mean(axis=-1, keepdims=True)


def squared(v):
    return np.sum(centered(v)**2, axis=-1)


def fraction(limit, value):
    """min(1, limit/value), taking the full share at zero discrepancy."""
    top, bot = np.broadcast_arrays(np.asarray(limit, float), np.asarray(value, float))
    if np.any(top < 0.) or np.any(bot < 0.) or not np.isfinite([top, bot]).all():
        raise ValueError("Need nonnegative finite inputs for a correction")
    return np.divide(top, bot, out=np.ones_like(bot), where=top < bot)


def limits(s, n, a, kind, length=65):
    """Upper scale and clipping limits for one or more uncentered second moments.

    s is the sum in original squared units. The last axis can index endpoints.
    """
    if (kind not in ("safe", "raw", "strata") or not isinstance(n, (int, np.integer)) or n < 1
            or not isinstance(length, (int, np.integer)) or length < 3
            or a < 0. or not np.isfinite(a)):
        raise ValueError("Invalid demand, size or bound")
    s = np.asarray(s, float)
    if np.any(s < 0.) or not np.isfinite(s).all() or np.any(s > n*a*a*(1.+1.e-9)+1.e-16):
        raise ValueError("Invalid sum of squares")
    if a == 0. or (kind == "raw" and n == 1):
        return np.zeros_like(s)
    def h(v):
        if kind == "safe":
            return 6.+np.log1p(v)
        if kind == "raw":
            return np.log(np.minimum(1.+v, n))
        return np.log(np.minimum(1.+v, np.maximum(float(length), v*length**2/n)))
    lo = scale = np.minimum(s/(a*a), float(n))
    hi = np.full_like(s, float(n))
    for _ in range(51):
        mid = .5*(lo+hi)
        accept = mid-2.*np.sqrt(mid*h(mid)) <= scale
        lo, hi = np.where(accept, mid, lo), np.where(accept, hi, mid)
    level = h(hi)
    return (a/n)*((4. if kind == "safe" else 0.)+np.sqrt(2.*hi*level)+(4./3.)*level)


def two_forms(gain, mean, alpha):
    """First row measured. Subsequent rows use independent simulated labels."""
    if (len(gain) < 2 or gain.shape[1:] != mean.shape or alpha.shape != gain.shape[:-1]
            or not np.isfinite(alpha).all() or np.any((alpha < 0.) | (alpha > 1.))):
        raise ValueError("Need a measured panel and matching simulated panels")
    delta = gain-mean
    c = alpha[..., None]*delta
    e = (1.-alpha[..., None])*delta
    first = gain[0]-c[0]+c[1:].mean(0)
    second = mean+e[0]-e[1:].mean(0)
    return first, second


def protected(gain, r, position=0):
    """Use centered scores in both movement limits and the trace objective."""
    if (gain.ndim != 3 or gain.shape[1] != 2 or not 0 <= position < len(gain)
            or np.any(gain[:, :, 0] != 0.)):
        raise ValueError("Expected two gain tables in reference coordinates")
    radii = np.broadcast_to(r, gain.shape[:2])
    result = np.empty(gain.shape[1:])
    worst, steps = 0., 0
    for i in range(2):
        z = adjust(centered(gain[:, i]), radii[:, i])
        row = z.values[position]
        result[i] = row-row[0]
        worst = max(worst, z.gap)
        steps = max(steps, z.iterations)
    return result, worst, steps


def estimates(sample, full=True):
    """Compare the practical, conservative and uncorrected rules on common draws."""
    a, s, mu, v, n = (sample.gains, sample.squares, sample.mean,
                       sample.variance, sample.n)
    if len(a) != 65 or a.shape[1:] != mu.shape or s.shape != (65, 2) or v.shape != (2,):
        raise ValueError("Use one actual and sixty-four simulated calibration panels")
    d2 = squared(a-mu)
    alpha = fraction(v, d2)
    first, second = two_forms(a, mu, alpha)
    out = dict(main=first, supplied=mu)
    rms = np.sqrt(squared(a-a.mean(0)).mean(0))
    diagnostics = dict(variance=v, share=alpha[0], shift=np.sqrt(d2[0]),
                       spread=rms, correction=np.sqrt(squared(first-(mu+(1.-alpha[0, :, None])*(a[0]-mu)))))
    if not full:
        return out, diagnostics
    out.update(initial=a[0], average=a.mean(0), excess=second,
               one=two_forms(a[:2], mu, alpha[:2])[1],
               naive=mu+(1.-alpha[0, :, None])*(a[0]-mu))
    for key, factor in (("half", .5), ("double", 2.)):
        out[key] = two_forms(a, mu, fraction(v*factor, d2))[0]
    out["clip"] = two_forms(a, mu, np.sqrt(alpha))[0]
    for key in ("safe", "raw"):
        r = limits(s[:2], n, sample.envelope, key)
        share = fraction(r, np.sqrt(d2[:2]))
        out[key] = two_forms(a[:2], mu, share)[1]
        diagnostics[key+"_share"] = share[0]
    gap, iterations = 0., 0
    for key, r in (("origin", np.sqrt(v)), ("spread", rms)):
        out[key], err, num = protected(a, r)
        gap, iterations = max(gap, err), max(iterations, num)
    diagnostics.update(gap=gap, iterations=iterations)
    return out, diagnostics


def stratified(sample):
    """P167 uses the observed column and 64 conditionally stratified columns."""
    a = sample.gains
    if len(a) != 65:
        raise ValueError("Use sixty-five strata")
    r = limits(sample.squares, sample.n, sample.envelope, "strata", length=len(a))
    raw, g1, n1 = protected(a, r)
    empirical, g2, n2 = protected(a, np.sqrt(sample.variance))
    return dict(latin=a.mean(0), latin_raw=raw, latin_empirical=empirical), max(g1, g2), max(n1, n2)
