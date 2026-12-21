"""P193 and P194. Keep the earlier estimates fixed and vary the readout."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments import exchange_policy as base, yardstick, strata as st
from experiments.exchange_numeric import observed, select
from experiments.landmark import block_split, inner
from experiments.ordered_pool import readout
from experiments.predictable_policy import cross
from experiments.strata_solver import solve

PRIMARY = "P191"
PREVIOUS = "P153"
DIRECT = "P145_observed"
MODEL = "P153_model"
SOURCES = (PREVIOUS, DIRECT, MODEL)
CONFIGS = {PRIMARY: (PREVIOUS, "three"), "P191_ordinary": (PREVIOUS, "ordinary"),
           "P191_high": (PREVIOUS, "high"), "P191_observed": (DIRECT, "three"),
           "P191_model": (MODEL, "three")}
DIAGNOSTICS = ("P191_center", "P191_project", "P191_mean")
# The observed P145 readout is already in the external earthquake references.
METHODS = (*CONFIGS, *DIAGNOSTICS, PREVIOUS, MODEL)


def pack(p, names):
    return "|".join(f"{names[k]}={p[k]:.17g}" for k in np.flatnonzero(p))


def prices(result, labels):
    rows = {}
    for name, p in zip(("low", "high_all", "high"), result.lotteries):
        rows[name+"_law"] = pack(p, labels)
        rows[name+"_support"] = int((p > 1.e-8).sum())
    return dict(**rows, distance=result.distance, charge=result.charge,
                share=result.share, gain=result.all_gain, high_gain=result.high_gain,
                high_cost=(1.-result.share)*result.distance,
                ordinary_cost=result.share*result.distance, incumbent=result.incumbent)


@dataclass
class Rule:
    cutoff: float
    plans: dict
    scores: dict
    searches: dict

    def issue(self, q):
        """No observations or test-wide statistics enter this function."""
        q = np.asarray(q, float)
        out = {key:readout(q, q[:, 0], plan) for key, plan in self.plans.items()}
        for name, run in self.searches.items():
            result = run.result
            if result.incumbent:
                values = [out[CONFIGS[name][0]]]*4
            else:
                values = st.issue(q, self.cutoff, result.lotteries, result.share).T
            out[name] = values[0]
            if name == PRIMARY:
                out.update(zip(DIAGNOSTICS, values[1:]))
        return out

    def describe(self, labels):
        for name, run in self.searches.items():
            g = self.scores[CONFIGS[name][0]]
            incumbent = self.plans[CONFIGS[name][0]]
            i, j, s = incumbent
            pair = (1.-s)*g[:, max(0, i)]+s*g[:, max(0, j)]
            a, b = pair/run.scales
            original = (a*a*b)**(1./3.) if min(a, b) > 0. else 0.
            yield dict(method=name, source=CONFIGS[name][0], family=CONFIGS[name][1],
                       old_first=labels[max(0, i)], old_second=labels[max(0, j)], old_share=s,
                       old_gain=pair[0], old_high_gain=pair[1], old_utility=original,
                       **prices(run.result, labels), steps=run.iterations, reason=run.reason,
                       lower=run.lower, upper=run.upper, gap=run.gap, scale=run.scales[0],
                       scale_high=run.scales[1])


def learn(q, t, w, scores, *, primary_only=False, max_steps=96):
    oracle = st.Oracle(q, t, w)
    use = (PREVIOUS,) if primary_only else SOURCES
    table = {k:oracle.scores(scores[k]) for k in use}
    plans = {k:select(g) for k, g in table.items()}
    searches = {name:solve(oracle, table[key], family, previous=plans[key],
                            max_steps=max_steps)
                for name, (key, family) in CONFIGS.items() if not primary_only or name == PRIMARY}
    return Rule(t, plans, table, searches)


@dataclass
class Panel:
    predictor: object
    probe: object
    rule: Rule

    def predict(self, b, inputs):
        rows = self.predictor.predict(b)
        warped, _ = self.probe.predict(b.dist, inputs)
        q = base.menu(rows, warped, self.rule.cutoff)
        return q, self.rule.issue(q)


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
    table, checks = cross(warped, q, y, w, seq, t, block_split(seq), PREVIOUS, scores[DIRECT])
    rule = learn(q, t, w, {**table, DIRECT:scores[DIRECT]})
    predictor = yardstick.fit(b, y, t, w)
    report = [dict(n=n, sequences=len(np.unique(seq)), high_n=int((y >= t).sum()),
                   high_groups=len(np.unique(seq[y >= t])), **row)
              for row in rule.describe(base.NAMES)]
    return Panel(predictor, probe, rule), report, checks


def gain_audit(panel, q, y):
    """Only after issuing a whole fold, compare forecasts to sharp row charges."""
    y = np.asarray(y, float)
    if not len(y) or y.shape != (len(q),) or not np.isfinite(y).all():
        raise ValueError("Expect finite held-out labels")
    rule = panel.rule
    point = rule.issue(q)
    high = y >= rule.cutoff
    oracle = st.Oracle(q, rule.cutoff, np.ones(len(y)))
    target = observed(y, high, q)
    for name, val in point.items():
        actual = np.abs(q[:, 0]-y)-np.abs(val-y)
        all_gain, high_gain = actual.mean(), (actual*high).mean()
        extra = {}
        if name in rule.searches:
            source = CONFIGS[name][0]
            z = rule.searches[name].result
            a, b = oracle.measure(z, target)
            extra = dict(fit=z.all_gain, fit_high=z.high_gain)
        elif name in rule.plans:
            source = name
            i, j, s = rule.plans[name]
            a, b = (1.-s)*target[:, max(i, 0)]+s*target[:, max(j, 0)]
            g = rule.scores[name]
            x, h = (1.-s)*g[:, max(i, 0)]+s*g[:, max(j, 0)]
            extra = dict(fit=x, fit_high=h)
        else:
            source = PREVIOUS
            a = b = np.nan
        if name in rule.searches or name in rule.plans:
            if not np.isfinite([a, b]).all() or a > all_gain+1.e-10 or b > high_gain+1.e-10:
                raise ArithmeticError("Violation of held-out certificate")
        moved = np.abs(point[source]-val)
        yield dict(method=name, source=source, test=len(y), test_high=int(high.sum()),
                   actual_point=all_gain, actual_point_high=high_gain,
                   oracle_lower=a, oracle_high=b, changed=int((moved > 1.e-9).sum()),
                   total_move=moved.sum(), high_changed=int((high & (moved > 1.e-9)).sum()),
                   **extra)
