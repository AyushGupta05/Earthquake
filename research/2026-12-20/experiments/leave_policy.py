"""P179. Adaptive weighting by the discrepancies in every other calibration group."""
import numpy as np

from experiments import exchange_policy as base
from experiments import yardstick
from experiments.landmark import block_split, inner
from experiments.menu_policy import Panel
from experiments.leave_gains import Panel as Design, NAMES


def alias(source, key):
    if key == "P172" or key.startswith("P153"):
        return key
    return source if key == "main" else f"{source}_{key}"


SOURCES = ("P177", "P177_pool")
NEW = tuple(alias("P177", key) for key in NAMES if key != "direct") + (
    "P177_pool", "P177_pool_product", "P177_pool_model")
ALL = (*NEW, *base.MAIN)


def cross(law, q, y, w, seq, t, split, source, direct):
    design = Design.from_bins(law, q, y, t)
    scores = {}
    logs = []
    for block in range(3):
        use = split == block
        mass = w[use].sum()/w.sum()
        estimates, stats = design.part(use).apply(q[use], y[use], t, seq[use], w[use],
                                                 [155, block])
        for key, z in estimates.items():
            scores[key] = scores.get(key, 0.) + mass*z
        logs.extend(dict(source=source, block=block, mass=mass, **line) for line in stats)
    np.testing.assert_allclose(scores.pop("direct"), direct, atol=1.e-10, rtol=1.e-9)
    np.testing.assert_allclose(scores["model"], np.average(design.prior.expected, axis=0, weights=w),
                               atol=1.e-10, rtol=1.e-9)
    if source == "P177_pool":
        scores = {k:scores[k] for k in ("main","product","model")}
    return {alias(source, name): result for name, result in scores.items()}, logs


def fit(b, inputs, y, w, seq, t):
    n = b.dist.n
    y, w = yardstick.vector(y, n), yardstick.vector(w, n)
    seq = np.asarray(seq)
    r = b.simple["mix"]
    if (np.any(w <= 0.) or seq.shape != (n,) or not np.isfinite(t)
            or not np.isfinite(seq).all() or len(inputs["P15"]) != n):
        raise ValueError("Invalid calibration panel")
    probe, _, warped = inner(b.dist, r, t, inputs, y, w, seq)
    rows = yardstick.crossfit(b, y, w, t, seq)
    q = base.menu(rows, warped, t)
    scores, _ = base.cross_tables(b.dist, r, y, w, seq, q, t)
    scores["P145_law"] = base.price_design(b.dist, warped, q, y, w, t)
    split = block_split(seq)
    info = []
    for name, law in zip(SOURCES, (warped, b.dist)):
        result, logs = cross(law, q, y, w, seq, t, split, name, scores["P145_observed"])
        scores.update(result)
        info.extend(logs)
    if set(scores) != set(ALL):
        raise ValueError("Missing gain estimates")
    plans = {key: base.plan(score) for key, score in scores.items()}
    # Keep the existing P145 law decision. Express its high gains on the
    # same unconditional scale as every other method when reporting.
    measure = (.5*scores["P145_observed"] + .25*scores["P177_pool_model"]
               + .25*scores["P177_model"])
    freq = np.average(.5*(y >= t) + .25*(1.-b.dist.prob(t)) + .25*(1.-warped.prob(t)),
                      weights=w)
    np.testing.assert_allclose(measure, scores["P145_law"]*np.array([[1.], [freq]]),
                               atol=1.e-10, rtol=1.e-9)
    scores["P145_law"] = measure
    predictor = yardstick.fit(b, y, t, w)
    report = []
    for name, (a, c, s) in plans.items():
        i, j = max(0, a), max(0, c)
        ma, hi = (1.-s)*scores[name][:, i]+s*scores[name][:, j]
        report.append(dict(method=name, n=n, sequences=len(np.unique(seq)),
                           high_n=int((y >= t).sum()), high_groups=len(np.unique(seq[y >= t])),
                           first=base.NAMES[i], second=base.NAMES[j], share=s, gain=ma, high_gain=hi))
    return Panel(predictor, probe, scores, t, plans), report, info
