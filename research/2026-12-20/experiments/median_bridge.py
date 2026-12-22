"""P219. Separate the gain to the ordinary median from the uncertain remainder."""
from dataclasses import dataclass

import numpy as np

from experiments import rank_response as ranks
from experiments import universal_rank as core
from experiments.coarse_policy import PRICES, gains_at, rates
from experiments.exchange_numeric import posterior, select
from experiments.frontier import wmed
from experiments.rank_games import vector
from experiments.universal_path import Decision, Frontier, path

PRIMARY = "P219"
PLAIN = "P219_original"
CENTER = "P219_center"
ORIGINAL_CENTER = "P219_original_center"
GRID = "P219_grid"
WORST = "P219_worst"
MODEL = "P219_model"
OBSERVED = "P219_observed"
FIXED = "P219_fixed"
MATCHED = "P219_median"
VERSIONS = (PRIMARY, PLAIN, CENTER, ORIGINAL_CENTER, GRID, WORST, MODEL, OBSERVED)
METHODS = (*VERSIONS, FIXED, MATCHED)


def totals(x):
    return np.array([x.sum(), x[1]])


def design(table, point, weight=None):
    p = np.column_stack((table.low, table.high))
    return core.Design(point, p, table.knots, weight)


def offsets(law, threshold, y, w, a, m):
    """Original frequency units. Split observed and integrated gains by class."""
    observed = w*(abs(a-y)-abs(m-y))
    g = np.array([observed[y < threshold].sum(), observed[y >= threshold].sum()])
    mean, high = np.einsum("i,ij->j", w, posterior(law, np.column_stack((a, m)), threshold)[:, :, 1])
    return g, np.array([mean-high, high])


@dataclass
class Selection:
    terms: tuple

    @classmethod
    def one(cls, decision):
        return cls(((decision, 1.),))

    def predict(self, dist, original):
        return sum(share*rule.apply(dist, original) for rule, share in self.terms)


def shifted(frontier, offset):
    return Frontier(frontier.overall+offset.sum(), frontier.high+offset[1], frontier.prices)


def by_grid(policy, fitted, dist, offset):
    scores = np.zeros((2, len(PRICES)))
    trace = []
    for i, price in enumerate(PRICES[1:], 1):
        x = Decision(price).apply(dist)
        z = core.lower(policy.constant, fitted.mass, dist, x)+offset
        scores[:, i] = totals(z)
        trace.append(dict(method=GRID, price=price, gain=z.sum(), high_gain=z[1],
                          support=z[0]+price*z[1]))
    plan = select(scores)
    terms = tuple((Decision(PRICES[i]), s) for i, s in rates(plan))
    return Selection(terms), gains_at(scores, plan), trace


@dataclass
class Pair:
    policy: core.Policy
    fitted: core.Design
    dist: core.Distribution
    boxes: tuple
    frontier: Frontier

    @classmethod
    def make(cls, data, boxes):
        policy = core.fit(data, boxes)
        dist = policy.issue(data)
        return cls(policy, data, dist, boxes, path(policy, data, dist))


def profile(name, pair, original, offset, minimum, maximum):
    """Check the design objective separately from the original reference."""
    old = original.anchor
    policy, fitted, dist = pair.policy, pair.fitted, pair.dist
    if name == GRID:
        picked, value, trace = by_grid(policy, fitted, dist, offset)
    else:
        frontier = shifted(pair.frontier, offset)
        decision, value = frontier.choose()
        picked = Selection.one(decision)
        trace = []
    x = picked.predict(dist, old)
    actual = totals(original.gains(pair.boxes, x))
    model = totals(fitted.gains(pair.boxes, x)+offset)
    # Do not count the original forecast's separately known zero as an
    # improvement earned by the new model. A mixture involving it uses
    # the sum of the individual lower bounds, justified by concavity.
    mixed = any(r.price == 0. for r, _ in picked.terms)
    score = np.zeros(2) if mixed else model
    violation = 0.
    for item, s in picked.terms:
        if item.price == 0.:
            continue
        point = item.apply(dist)
        predicted = core.lower(policy.constant, fitted.mass, dist, point)
        raw = fitted.gains(pair.boxes, point)
        if mixed:
            score += s*totals(raw+offset)
        error = np.max(abs(predicted-raw))
        violation = max(violation, error)
        if name != GRID:
            z = predicted+offset
            trace.append(dict(method=name, price=item.price, gain=z.sum(), high_gain=z[1],
                              support=z[0]+item.price*z[1], violation=error))
    if name == GRID:
        violation = max(violation, np.max(value-score))
    else:
        violation = max(violation, np.max(abs(value-score)))
    if not np.isfinite(np.r_[actual, score, value, violation]).all() or violation > 1.e-8:
        raise ArithmeticError("Decision did not attain its fitted gain")
    y, s = picked.terms[0]
    changed = (abs(x-old) > 1.e-9).mean()
    conflict = offset > maximum+1.e-10
    report = dict(method=name, first=y.price, second=picked.terms[-1][0].price,
                  share=y.share if len(picked.terms) == 1 else 1.-s, lower=value[0],
                  lower_high=value[1], inductive=score[0], inductive_high=score[1],
                  direct=actual[0], direct_high=actual[1], moved=changed,
                  violation=violation, offset_low=offset[0], offset_high=offset[1],
                  min_low=minimum[0], min_high=minimum[1], max_low=maximum[0],
                  max_high=maximum[1], conflict_low=bool(conflict[0]),
                  conflict_high=bool(conflict[1]), segments=len(pair.frontier.prices),
                  switches=policy.changes)
    return picked, report, trace


@dataclass
class Rules:
    policies: dict
    selections: dict
    logs: list
    checks: list
    threshold: float

    def apply(self, law, anchor):
        a = vector(anchor, law.n)
        table = ranks.Map.make(law, self.threshold)
        m = law.quantile(.5)
        original, median = design(table, a), design(table, m)
        laws = {name:p.issue(original if name in (PLAIN, ORIGINAL_CENTER) else median)
                for name, p in self.policies.items()}
        out = {}
        for name, rule in self.selections.items():
            parent = name if name in laws else PRIMARY
            out[name] = rule.predict(laws[parent], a)
        best = self.selections[PRIMARY]
        out[FIXED] = best.predict(laws[CENTER], a)
        price = best.terms[0][0].price
        out[MATCHED] = wmed(law, self.threshold, [price])[:, 0] if price else a
        return out


def fit(law, threshold, anchor, weight, y, seq):
    a, w, labels = (vector(x, law.n) for x in (anchor, weight, y))
    if np.any(w <= 0.) or not np.isfinite(w.sum()):
        raise ValueError("Need positive frequencies")
    w = w/w.sum()
    table = ranks.Map.make(law, threshold)
    m = law.quantile(.5)
    boxes, size = ranks.calibrate(law, table, labels, seq, w)
    original, median = design(table, a, w), design(table, m, w)
    measured, model = offsets(law, threshold, labels, w, a, m)
    mix = .5*(measured+model)
    choices = {PRIMARY:mix, MODEL:model, OBSERVED:measured, GRID:mix, CENTER:mix}
    profiles, decisions, notes, checks = {}, {}, [], []
    for kind, data, source, names in (
            (PRIMARY, median, ranks.PRIMARY, (PRIMARY, MODEL, OBSERVED, WORST, GRID)),
            (CENTER, median, ranks.CENTER, (CENTER,)),
            (PLAIN, original, ranks.PRIMARY, (PLAIN,)),
            (ORIGINAL_CENTER, original, ranks.CENTER, (ORIGINAL_CENTER,))):
        bands = boxes[source]
        pair = Pair.make(data, bands)
        profiles[kind] = pair.policy
        lo = original.gains(bands, data.anchor)
        hi = -data.gains(bands, original.anchor)
        if np.any(lo > hi+1.e-10):
            raise ArithmeticError("Invalid offset interval")
        for name in names:
            picked, report, trace = profile(name, pair, original, choices.get(name, lo), lo, hi)
            report.update(effective_low=size[0], effective_high=size[1])
            decisions[name] = picked
            notes.append(report)
            checks.extend(trace)
    return Rules(profiles, decisions, notes, checks, threshold)
