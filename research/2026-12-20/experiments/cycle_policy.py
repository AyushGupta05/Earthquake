"""P199-200. A single prediction vector with alternative midpoint certificates."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from experiments import exchange_policy as base, yardstick
from experiments.exchange_numeric import select
from experiments.landmark import block_split, inner
from experiments.midpoint import Law, Dense, PREVIOUS, DIRECT, MODEL, JOINT, recover, continuous
from experiments.ordered_pool import readout
from experiments.pair_cycles import Auction, utility
from experiments.strata import times
from experiments.strata_policy import Panel, pack

PRIMARY, SHARED, DENSE = "P197", "P197_shared", "P197_dense"
SOURCES = (PREVIOUS, DIRECT, MODEL)
CONFIGS = {PRIMARY:(PREVIOUS, "two"), SHARED:(PREVIOUS, "shared"), DENSE:(PREVIOUS, "point"),
           "P197_observed":(DIRECT, "two"), "P197_observed_shared":(DIRECT, "shared"),
           "P197_observed_split":(DIRECT, "split"), "P197_model":(MODEL, "two"),
           "P197_model_shared":(MODEL, "shared"), "P197_model_split":(MODEL, "split"),
           "P197_coherent":(JOINT, "split")}
METHODS = (*CONFIGS, PREVIOUS, MODEL, JOINT)


def pair_plan(m, old):
    i, j, s = old
    p = np.zeros(m)
    p[max(0, i)] += 1.-s
    p[max(0, j)] += s
    return p, np.stack([np.diag(p)]*2)


def solve(solver, start):
    z = solver.optimize(initial=start)
    if z.lower == 0.:
        # With no positive utility retain the supplied rule. In particular,
        # the old no-high decision maximizes estimated ordinary gain.
        p = .5*(start[0].sum(0)+start[0].sum(1))
        z = replace(z, edges=start, p=p, gains=solver.score(start),
                    status="fallback" if z.status != "limit" else "limit")
    return z


def weights_text(z, labels):
    if not hasattr(z, "edges"):
        return {}
    out = {}
    for key, block in zip(("first", "second"), z.edges):
        out[key] = "|".join(f"{labels[i]}+{labels[j]}={block[i, j]:.17g}"
                            for i, j in zip(*np.nonzero(block)))
    return out


@dataclass
class Rule:
    cutoff: float
    plans: dict
    scores: dict
    searches: dict
    actual: dict

    def issue(self, q):
        q = np.asarray(q, float)
        if (q.ndim != 2 or q.shape[1] != len(self.searches[PRIMARY].p)
                or not np.isfinite(q).all()):
            raise ValueError("Invalid deployment menu")
        out = {key:readout(q, q[:, 0], plan) for key, plan in self.plans.items()}
        past = {k:pair_plan(q.shape[1], v)[0] for k, v in self.plans.items()}
        delta = q-q[:, :1]
        for name, result in self.searches.items():
            source = CONFIGS[name][0]
            if np.array_equal(result.p, past[source]):
                out[name] = out[source]
            else:
                out[name] = q[:, 0]+times(delta, result.p)
        return out

    def diagnostics(self, labels=None):
        for name, z in self.searches.items():
            source, kind = CONFIGS[name]
            old_p, _ = pair_plan(len(z.p), self.plans[source])
            old_g = np.einsum("ij,j->i", self.scores[source], old_p)
            old = utility(*(old_g/z.scales))
            actual = self.actual[name]
            edges = hasattr(z, "edges")
            distinct = np.abs(z.edges[0]-z.edges[1]).sum()*.5 if edges else 0.
            meta = dict(method=name, source=source, family=kind, original=old, lower=z.lower,
                        upper=z.upper, gap=z.gap, steps=z.calls, reason=z.status,
                        stopped=z.status == "limit", support=int((z.p > 1.e-8).sum()),
                        gain=z.gains[0], high_gain=z.gains[1], point_gain=actual[0],
                        point_high_gain=actual[1], scale=z.scales[0], scale_high=z.scales[1],
                        price=z.price if edges else np.nan, difference=distinct,
                        different=bool(distinct > 1.e-9), improved=z.lower > old+1.e-10,
                        moved=np.max(abs(z.p-old_p)) > 1.e-9)
            if labels is not None:
                i, j, s = self.plans[source]
                meta.update(old_first=labels[max(0, i)], old_second=labels[max(0, j)],
                            old_share=s, old_gain=old_g[0], old_high_gain=old_g[1],
                            law=pack(z.p, labels), **weights_text(z, labels))
            yield meta


def learn(law, original):
    tables = law.tables(original)
    scores = {**original, JOINT:np.diagonal(tables[JOINT], axis1=1, axis2=2).copy()}
    plans = {key:select(g) for key, g in scores.items()}
    solutions = {}
    m = law.q.shape[1]
    for source in (*SOURCES, JOINT):
        table = tables[source]
        _, vertex = pair_plan(m, plans[source])
        sd = np.max(np.abs(table), axis=(1, 2))
        sa = max(sd[0], sd[1], 1.e-14)
        scales = np.array([sa, max(sd[1], sa*1.e-8)])
        shared = solve(Auction(table, shared=True, scales=scales), vertex)
        unrestricted = split = None
        for name, (key, kind) in CONFIGS.items():
            if key != source:
                continue
            if kind == "shared":
                z = shared
            elif kind == "two":
                unrestricted = solve(Auction(table, scales=scales), shared.edges)
                z = unrestricted
            elif kind == "split":
                # The low/high program includes every shared pair law.
                split = solve(Auction(table, disjoint=True, scales=scales), shared.edges)
                z = split
            elif kind == "point":
                start = unrestricted.p
                tail_present = ((law.above & (law.fraction[:, 1] > 0.))
                                | (~law.empty & (law.fraction[:, 1] < 1.)))
                if not tail_present.any():
                    z = Dense(start, law.score(start), scales, 0., 0., 0, "zero mass")
                else:
                    z = continuous(law, start, scales)
            else:
                raise ValueError(kind)
            if kind in ("two", "split") and z.upper < shared.lower-1.e-8:
                raise ArithmeticError("Shared solution lost")
            if kind == "point" and z.lower < unrestricted.lower-1.e-8:
                raise ArithmeticError("Point method lost its feasible start")
            solutions[name] = z
        if split is not None and unrestricted is not None and split.upper < unrestricted.lower-1.e-8:
            raise ArithmeticError("Split refinement lost the overlapping solution")
    actual = {}
    for name, z in solutions.items():
        source, kind = CONFIGS[name]
        value = law.score(z.p, source)
        if (value < z.gains-1.e-9).any():
            raise ArithmeticError("The fitted mean failed to dominate its certificate")
        actual[name] = value
    return Rule(law.t, plans, scores, solutions, actual)


def fit(b, inputs, y, w, seq, t):
    n = b.dist.n
    y, w = yardstick.vector(y, n), yardstick.vector(w, n)
    seq = np.asarray(seq)
    if (np.any(w <= 0.) or seq.shape != (n,) or not np.isfinite(t)
            or not np.isfinite(seq).all() or len(inputs["P15"]) != n):
        raise ValueError("Invalid calibration panel")
    probe, _, warped = inner(b.dist, b.simple["mix"], t, inputs, y, w, seq)
    rows = yardstick.crossfit(b, y, w, t, seq)
    q = base.menu(rows, warped, t)
    frac, old, logs = recover(warped, q, y, t, seq, w, split=block_split(seq))
    # Preserve the reference's precise reduction order before rounding scores.
    original, _ = base.cross_tables(b.dist, b.simple["mix"], y, w, seq, q, t)
    np.testing.assert_allclose(old[DIRECT], original[DIRECT], rtol=1.e-9, atol=1.e-10)
    old[DIRECT] = original[DIRECT]
    rule = learn(Law(warped, q, y, t, w, frac), old)
    predictor = yardstick.fit(b, y, t, w)
    report = [dict(n=n, sequences=len(np.unique(seq)), high_n=int((y >= t).sum()),
                   high_groups=len(np.unique(seq[y >= t])), **row)
              for row in rule.diagnostics(base.NAMES)]
    return Panel(predictor, probe, rule), report, logs


def gain_audit(panel, q, y):
    """Post-issuance audit on true risks of active pairs, including the dense control."""
    rule = panel.rule
    point = rule.issue(q)
    y = np.asarray(y, float)
    high = y >= rule.cutoff
    reference = np.abs(y-q[:, 0])
    seen = {}

    def pair(i, j):
        if (i, j) not in seen:
            v = reference-np.abs(y-.5*(q[:, i]+q[:, j]))
            seen[i, j] = np.array([v.mean(), np.mean(v*high)])
        return seen[i, j]

    def measure(block):
        return sum(block[i, j]*pair(i, j) for i, j in zip(*np.nonzero(block)))

    for name, val in point.items():
        gain = reference-np.abs(val-y)
        actual = np.array([gain.mean(), (gain*high).mean()])
        if name in rule.plans:
            source = name
            p, edges = pair_plan(q.shape[1], rule.plans[name])
            pred = np.einsum("ij,j->i", rule.scores[name], p)
            fitted = np.full(2, np.nan)
            a, b = measure(edges[0])
        else:
            source, kind = CONFIGS[name]
            z = rule.searches[name]
            pred, fitted = z.gains, rule.actual[name]
            if kind == "point":
                a, b = np.nan, np.nan
            else:
                low, high_a = measure(z.edges[0])
                b = measure(z.edges[1])[1]
                a = low-high_a+b if kind == "split" else low
        if name != DENSE and (not np.isfinite([a, b]).all() or min(actual-[a, b]) < -1.e-9):
            raise ArithmeticError("Held-out midpoint bound failed")
        moved = np.abs(point[source]-val)
        other = np.abs(point[SHARED]-val)
        yield dict(method=name, source=source, test=len(y), test_high=int(high.sum()),
                   actual_point=actual[0], actual_point_high=actual[1], oracle_lower=a,
                   oracle_high=b, fit=pred[0], fit_high=pred[1],
                   fit_point=fitted[0], fit_point_high=fitted[1],
                   changed=int((moved > 1.e-9).sum()), total_move=moved.sum(),
                   high_changed=int((high & (moved > 1.e-9)).sum()),
                   vs_shared=int((other > 1.e-9).sum()), move_shared=other.sum())
