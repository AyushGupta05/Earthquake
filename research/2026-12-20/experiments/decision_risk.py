"""Comparison of three fixed risk selection rules on block calibration data."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.frontier import wmed


ALPHA = .05
SEED = 5801
RATIOS = 2.**(np.arange(1, 17, dtype=float)/2.)
TILTS = tuple(f"tilt_{i:02d}" for i in range(1, 17))
MENU = ("mix", "plain", "LDS", "DenseWeight", "catFitMAE", "catFitRMSE", *TILTS, "pool")
BASE = len(MENU)-1
RULES = ("empirical", "bonferroni", "pareto")


def tilts(f, t):
    a = wmed(f, t, RATIOS)
    if not np.isfinite(a).all():
        raise ArithmeticError("Invalid weighted medians")
    return dict(zip(TILTS, a.T))


def halves(groups):
    blocks, ids = np.unique(groups, return_inverse=True)
    order = np.random.default_rng(SEED).permutation(len(blocks))
    return np.isin(ids, order[:len(order)//2])


@dataclass(frozen=True)
class Loss:
    ordinary: np.ndarray
    high: np.ndarray
    delta: np.ndarray
    p: np.ndarray


def losses(matrix, y, w, groups, t):
    """Conditional block Hoeffding comparison. The final column is the incumbent."""
    if (y.ndim != 1 or matrix.ndim != 2 or len(matrix) != len(y) or not len(y)
            or not matrix.shape[1] or w.shape != y.shape or groups.shape != y.shape
            or not np.isfinite(matrix).all() or not np.isfinite([y, w]).all()
            or not np.isfinite(t) or np.any(w <= 0.) or not np.any(y >= t)):
        raise ValueError("Invalid or empty calibration sample")
    _, ids = np.unique(groups, return_inverse=True)
    cost = abs(matrix-y[:, None])
    big = y >= t
    average = np.average(cost, axis=0, weights=w)
    tail = np.average(cost[big], axis=0, weights=w[big])
    d = np.sum(w[:, None]*(cost-cost[:, -1:]), axis=0)
    length = w[:, None]*abs(matrix-matrix[:, -1:])
    total = np.zeros((int(ids.max())+1, matrix.shape[1]))
    np.add.at(total, ids, length)
    sum_sq = np.sum(total*total, axis=0)
    score = np.divide(np.minimum(0., d), np.sqrt(sum_sq),
                      out=np.zeros_like(d), where=sum_sq > 0.)
    p = np.exp(-.5*np.square(score))
    return Loss(average, tail, d, p)


def nondominated(loss):
    """Retain ties, drop points strictly dominated on at least one coordinate."""
    x, y = loss.ordinary, loss.high
    keep = []
    for i in range(len(x)-1):
        better = (x <= x[i]) & (y <= y[i]) & ((x < x[i]) | (y < y[i]))
        if not better.any():
            keep.append(i)
    return sorted(keep, key=lambda i:(loss.p[i], y[i], x[i], i))


def sequence(screen, valid):
    accepted = []
    order = nondominated(screen)
    for i in order:
        if valid.p[i] >= ALPHA:
            break
        accepted.append(i)
    return accepted, order


def pick(loss, accepted):
    return min([*accepted, BASE], key=lambda i:(loss.high[i], loss.ordinary[i], i))


def choose(cal, y, w, groups, t):
    """Only fitting-set forecasts, calibration labels, weights and blocks enter selection."""
    matrix = np.column_stack([cal[k] for k in MENU]).astype(float)
    if (len(matrix) != len(y) or groups.shape != y.shape or w.shape != y.shape
            or not np.isfinite(matrix).all() or not np.isfinite([w, y]).all()
            or (w <= 0.).any() or not np.isfinite(t)):
        raise ValueError("Mismatched risk panel")
    flags = y >= t
    first = halves(groups)
    plans, log = {}, []

    def record(name, loss=None, accepted=(), order=()):
        i = BASE if loss is None else pick(loss, accepted)
        plans[name] = MENU[i]
        log.append(dict(method=name, selected=MENU[i], accepted=len(accepted),
                        order="|".join(MENU[j] for j in order), missing_high=loss is None,
                        selected_p=None if loss is None else float(loss.p[i]),
                        cal_high=int(flags.sum()), screen_high=int(flags[first].sum())))

    if flags.any():
        all_rows = losses(matrix, y, w, groups, t)
        record("empirical", all_rows, np.flatnonzero(all_rows.delta[:BASE] <= 0.))
        record("bonferroni", all_rows, np.flatnonzero(all_rows.p[:BASE] <= ALPHA/BASE))
    else:
        record("empirical")
        record("bonferroni")
    if flags[first].any() and flags[~first].any():
        def stats(use):
            return losses(matrix[use], y[use], w[use], groups[use], t)
        screen, valid = stats(first), stats(~first)
        record("pareto", valid, *sequence(screen, valid))
    else:
        record("pareto")
    return plans, log
