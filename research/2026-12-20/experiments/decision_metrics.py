"""Record-weighted absolute errors, high support, paired deletion and descriptive uncertainty."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import fsum

import numpy as np
from scipy.stats import t as student


def avg(x):
    return float(np.mean(x, dtype=float)) if len(x) else np.nan


def upper_errors(x):
    """Empirical upper-tail averages with exactly 5% and 1% mass, splitting a boundary tie."""
    if not len(x):
        return np.nan, np.nan
    n = len(x)
    q = [(n//d, (n % d)/d) for d in (20, 100)]
    ordered = np.partition(-x, [k for k, _ in q])
    return tuple(float((-ordered[:k].sum()-r*ordered[k])/(k+r)) for k, r in q)


@lru_cache(maxsize=None)
def critical(n, family):
    return student.ppf([.975, 1.-.05/family], n-1)


@dataclass(frozen=True)
class Groups:
    index: np.ndarray
    counts: np.ndarray

    @classmethod
    def make(cls, group):
        if group.ndim != 1:
            raise ValueError("Invalid groups")
        _, ids, counts = np.unique(group, return_inverse=True, return_counts=True)
        return cls(ids, counts)

    def totals(self, d):
        return np.bincount(self.index, weights=d, minlength=len(self.counts))

    def equal(self, d):
        return avg(self.totals(d)/self.counts)

    def jackknife(self, d, family):
        sums = self.totals(d)
        m = len(sums)
        info = dict(blocks=m, equal=avg(sums/self.counts),
                    block_help=int((sums < 0.).sum()), block_harm=int((sums > 0.).sum()))
        if m < 2:
            return dict(**info, leave=np.nan, best_leave=np.nan, se=np.nan,
                        lower=np.nan, upper=np.nan, family_upper=np.nan)
        # Summing what remains on either side avoids cancellation for a dominant block.
        left = np.r_[0., np.cumsum(sums[:-1])]
        right = np.r_[np.cumsum(sums[:0:-1])[::-1], 0.]
        leave = (left+right)/(len(d)-self.counts)
        se = np.sqrt((m-1.)/m*np.square(leave-avg(leave)).sum())
        interval, simultaneous = critical(m, family)*se
        value = avg(d)
        return dict(**info, leave=leave.max(), best_leave=leave.min(), se=se,
                    lower=value-interval, upper=value+interval, family_upper=value+simultaneous)


def passes(all_delta, high_delta):
    return bool(all_delta <= 0. and high_delta < 0.)


def win(a, b, high):
    return passes(avg(a-b), avg(a[high]-b[high]))


def accurate(d):
    if not len(d):
        return np.nan
    return fsum(d)/len(d)


class Sample:
    def __init__(self, y, threshold, group, event=None, family=30):
        if (y.ndim != 1 or not len(y) or not np.isfinite(y).all() or not np.isfinite(threshold)
                or group.shape != y.shape or (event is not None and event.shape != y.shape)
                or family not in (8, 30)):
            raise ValueError("Incomplete paired sample")
        self.y = np.asarray(y, float)
        self.t = threshold
        self.high = big = self.y >= threshold
        self.groups = Groups.make(group), Groups.make(group[big])
        self.events = (Groups.make(event), Groups.make(event[big])) if event is not None else None
        self.family = family

    def support(self):
        hi = self.high
        groups, high_groups = self.groups
        event, event_high = ((len(q.counts) for q in self.events) if self.events else (None, None))
        return dict(threshold=self.t, n=len(hi), high=int(hi.sum()), prevalence=avg(hi),
                    blocks=len(groups.counts), high_blocks=len(high_groups.counts),
                    events=event, high_events=event_high,
                    largest_high_share=high_groups.counts.max()/hi.sum() if hi.any() else np.nan)

    def losses(self, a):
        if a.shape != self.y.shape or not np.isfinite(a).all():
            raise ValueError("Nonfinite or missing prediction")
        return np.abs(np.asarray(a, float)-self.y)

    def summary(self, a):
        h = self.high
        loss = self.losses(a)
        tail = loss[h]
        worst5, worst1 = upper_errors(loss)
        rare5, rare1 = upper_errors(tail)
        event, rare_event = ((self.events[0].equal(loss), self.events[1].equal(tail))
                             if self.events else (np.nan, np.nan))
        above = a >= self.t
        return dict(mae=avg(loss), mae_high=avg(tail), mae_below=avg(loss[~h]),
                    cvar05=worst5, cvar01=worst1, high_cvar05=rare5, high_cvar01=rare1,
                    block_mae=self.groups[0].equal(loss), high_block_mae=self.groups[1].equal(tail),
                    event_mae=event, high_event_mae=rare_event, bias=avg(a-self.y),
                    high_bias=avg(a[h]-self.y[h]), hit=int(above[h].sum()),
                    false_alarm=int(above[~h].sum()), miss=int((~above[h]).sum()))

    def paired(self, a, b):
        h = self.high
        left, right = self.losses(a), self.losses(b)
        diff = left-right
        tail = diff[h]
        delta, dh = avg(diff), avg(tail)
        ordinary = self.groups[0].jackknife(diff, self.family)
        rare = self.groups[1].jackknife(tail, self.family)
        event, high_event = ((self.events[0].equal(diff), self.events[1].equal(tail))
                             if self.events else (np.nan, np.nan))
        mae, high_mae, base, base_high = avg(left), avg(left[h]), avg(right), avg(right[h])
        decision = passes(delta, dh)
        # Also audit near-zero signs with compensated sums of paired differences.
        precise = accurate(diff) if abs(delta) < 1.e-9*max(1., base, mae) else delta
        precise_high = accurate(tail) if abs(dh) < 1.e-9*max(1., base_high, high_mae) else dh
        binary32 = lambda v: abs(v.astype("f4").astype(float)-self.y)
        rounded = binary32(a)-binary32(b)
        f32, f32h = avg(rounded), avg(rounded[h])
        return dict(mae=mae, mae_high=high_mae, base=base, base_high=base_high,
                    delta=delta, delta_high=dh, below=avg(diff[~h]), paired=decision,
                    percent=100.*delta/base if base > 0. else np.nan,
                    percent_high=100.*dh/base_high if base_high > 0. else np.nan,
                    event=event, event_high=high_event,
                    helped=int((tail < 0.).sum()), harmed=int((tail > 0.).sum()),
                    unchanged=int((tail == 0.).sum()), changed=int((a != b).sum()),
                    cross_up=int(((a >= self.t) & (b < self.t)).sum()),
                    cross_down=int(((a < self.t) & (b >= self.t)).sum()),
                    different_means=passes(mae-base, high_mae-base_high),
                    compensated=passes(precise, precise_high), f32=f32, f32_high=f32h,
                    f32_pass=passes(f32, f32h), checkable=len(self.groups[1].counts) >= 2,
                    survives=decision and passes(ordinary["leave"], rare["leave"]),
                    family_pass=decision and passes(ordinary["family_upper"], rare["family_upper"]),
                    **ordinary, **{k+"_high":v for k, v in rare.items()})
