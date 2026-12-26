"""Paired, sequence-aware reporting for the three single-station deadlines."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from experiments.replay import DURATIONS, THRESHOLDS


def jackknife(loss_difference, group):
    """Delete each occupied sequence once. The estimand weights records equally."""
    count = np.bincount(group)
    total = np.bincount(group, weights=loss_difference)
    total, count = total[count > 0], count[count > 0]
    n = len(total)
    if n < 2:
        raise ValueError("At least two independent groups needed")
    point = total.sum()/count.sum()
    leave = (total.sum()-total)/(count.sum()-count)
    se = np.sqrt((n-1)/n*np.square(leave-leave.mean()).sum())
    c = student.ppf(.975, n-1)*se
    simultaneous = student.ppf(1-.05/30, n-1)*se
    return dict(delta=point, se=se, lower=point-c, upper=point+c,
                upper_family=point+simultaneous, leave_min=leave.min(),
                leave_max=leave.max(), groups=n, wins=(total < -1.e-9).sum(),
                losses=(total > 1.e-9).sum())


def event_avg(values, event):
    n = np.bincount(event)
    occupied = n > 0
    return (np.bincount(event, weights=values)[occupied] / n[occupied]).mean()


def worst(err, fraction=.05):
    k = max(1, int(np.ceil(len(err)*fraction)))
    return np.partition(err, -k)[-k:].mean()


def summarize(y, event, cluster, threshold, x, ref, jack=True):
    if not np.isfinite(x).all() or not np.isfinite(ref).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite predictions or targets")
    tail = y >= threshold
    small = y < 3.5
    err = np.abs(x-y)
    diff = err-np.abs(ref-y)
    out = dict(records=len(y), high_records=int(tail.sum()), high_events=np.unique(event[tail]).size,
               MAE=err.mean(), tail_MAE=err[tail].mean(), event_tail=event_avg(err[tail], event[tail]),
               bias=(x-y).mean(), tail_bias=(x-y)[tail].mean(), CVaR95=worst(err), CVaR99=worst(err, .01),
               non_tail_MAE=err[~tail].mean(), FP4_per10k=1.e4*(x[small] >= 3.95).mean() if small.any() else np.nan,
               alert_flips=np.count_nonzero((x >= 3.95) != (ref >= 3.95)),
               change_rate=(np.abs(x-ref) > 1.e-7).mean(),
               tail_improved=np.sum(diff[tail] < -1.e-7), tail_harmed=np.sum(diff[tail] > 1.e-7),
               max_tail_increase=diff[tail].max(), d_event_tail=event_avg(diff[tail], event[tail]),
               d_MAE=diff.mean(), d_tail=diff[tail].mean())
    if jack:
        for k, v in jackknife(diff, cluster).items():
            out["all_"+k] = v
        for k, v in jackknife(diff[tail], cluster[tail]).items():
            out["high_"+k] = v
    return out


def metadata(folder, cat, full=True):
    with np.load(Path(folder) / "meta.npz") as data:
        y, fold, ev, group = (data[key] for key in ("mag", "fold", "event", "cluster"))
    if full:
        expected = {"instance": (1159249, 31, 11), "chile": (505666, 12, 8),
                    "geofon": (31020, 50, 46), "stead": (996894, 718, 456),
                    "cwa": (1189768, 317, 103)}
        high = y >= THRESHOLDS[cat]
        actual = len(y), len(np.unique(ev[high])), len(np.unique(group[high]))
        if actual != expected[cat]:
            raise ValueError(f"Recheck {cat}: found {actual}, expected {expected[cat]}")
    if np.min(ev) < 0 or np.min(group) < 0 or set(fold) != set(range(5)):
        raise ValueError("Unexpected cluster, event or fold")
    for i in (ev, group):
        f = np.full(int(i.max())+1, -1)
        f[i] = fold
        if not np.array_equal(f[i], fold):
            raise ValueError("Split leakage")
    return y.astype(float), fold, ev.astype(int), group.astype(int)


def table_for(cat, outputs, y, ev, group, baseline="mix", full_jack=True):
    result = []
    for name, x in outputs.items():
        if x.shape != (len(y), 3):
            raise ValueError("Incorrect prediction shape")
        for j, sec in enumerate(DURATIONS):
            summary = summarize(y, ev, group, THRESHOLDS[cat], x[:, j], outputs[baseline][:, j],
                                jack=full_jack)
            result.append(dict(catalogue=cat, seconds=sec, method=name, reference=baseline, **summary))
    return pd.DataFrame(result)
