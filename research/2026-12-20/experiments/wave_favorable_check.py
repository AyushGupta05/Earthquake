"""Check all high-only optima by an independent exact two-dimensional calculation."""
from __future__ import annotations

import argparse
from fractions import Fraction
from math import inf, isclose
from pathlib import Path

import numpy as np

from experiments import wave_public as audit


def _scaled(x):
    # Every finite binary64 number is a multiple of 2**-1074.
    n, d = float(x).as_integer_ratio()
    return n << (1075-d.bit_length())


def rays(xy):
    """Tightest projection of the required high improvement against both controls."""
    if not xy:
        raise ValueError("No high records")
    directions = {(1, 0), (0, 1)}
    directions.update((abs(b), abs(a)) for a, b in xy if a*b < 0)
    lowest = Fraction(1)
    for u, v in directions:
        pos = neg = 0
        for a, b in xy:
            z = a*u+b*v
            if z > 0:
                pos += z
            else:
                neg -= z
        if not neg and pos:
            return None
        if neg:
            lowest = max(lowest, Fraction(pos, neg))
    return lowest


def high(y, seq, models):
    """Inputs restricted to the high recordings. No grouped sums reused."""
    groups = {}
    for i, val in enumerate(y):
        code = int(seq[i])
        error = groups.setdefault(code, [0, 0, 0])
        true = _scaled(val)
        for j, pred in enumerate(models):
            error[j] += abs(_scaled(pred[i])-true)
    return rays([(50*a-49*b, 50*a-49*c) for a, b, c in groups.values()])


def direct_lp(y, cut, seq, models):
    """An approximate independent formulation in the original positive weights."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, eye, hstack, vstack

    large = y >= cut
    _, ids = np.unique(seq, return_inverse=True)
    a, b, c = (np.abs(y-p) for p in models)
    v = np.array([np.bincount(ids, w) for w in
                  ((a-.98*b)*large, (a-.98*c)*large, a-b, a-c)])
    n = len(v[0])
    # Variables (w_1,...,w_n, R) in [1,infinity). Require v*w <= 0 and w_i <= R.
    norm = np.max(np.abs(v), axis=1)
    m = np.where(norm == 0, 1., norm)
    top = hstack([csr_matrix(v/m[:, None]), csr_matrix((4, 1))])
    bottom = hstack([eye(n), -np.ones((n, 1))])
    sol = linprog(np.r_[np.zeros(n), 1.], A_ub=vstack([top, bottom], format="csr"),
                  b_ub=np.zeros(n+4), bounds=(1, None), method="highs",
                  options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9})
    if sol.status == 2:
        return inf
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol.fun


def check(*, seal_a, aggregate_a, results=Path("results"), root=Path(".cache"),
          out=Path(".cache/wave-study-26dec")):
    audit.digest(seal_a)
    audit.digest(aggregate_a)
    audit.verify("A", results, seal_a=seal_a, aggregate_a=aggregate_a)
    from experiments import wave_score as reader

    lock = reader.locks(results/"wave", "A", seal_a)
    fields = ("tag", "seconds", "readout")
    cases = {(tag, sec, key) for tag, sec in audit.CELLS for key in audit.TRACK}
    records = audit.table(results/"wave/favorable.csv", fields, cases)
    exact = floating = impossible = 0
    discrepancy = 0.
    for tag in audit.CUT:
        inputs = reader.raw(root, tag)
        y, cut, fold, _, seq, _ = inputs
        target = reader.seal.target_binding(*inputs)
        audit.need(cut == audit.CUT[tag] and
                   all(lock[tag, k, t]["targets"] == target for k in audit.FOLD for t in audit.TIME),
                   "Different raw cohorts")
        mask = y >= cut
        for t in audit.TIME:
            all_preds = reader.panel(out, "A", tag, fold, t, {"A": lock})
            for key, fmt in audit.TRACK.items():
                row = records[tag, t, key]
                p = [all_preds[fmt.format(arm)] for arm in ("pair", "ordinary", "shuffled")]
                answer = high(y[mask], seq[mask], [x[mask] for x in p])
                if answer is None:
                    audit.need(row["high_minimum"] == row["both_minimum"] == "inf", "Expected infeasible")
                    impossible += 1
                else:
                    audit.need(float(answer) == audit.number(row, "high_minimum"), "High bound differs")
                exact += 1
                if row["high_minimum"] != row["both_minimum"]:
                    value = direct_lp(y, cut, seq, p)
                    expected = float(row["both_minimum"])
                    audit.need(isclose(value, expected, rel_tol=1e-7, abs_tol=1e-8), "Full LP differs")
                    if value != inf:
                        discrepancy = max(discrepancy, abs(value-expected))
                    floating += 1
            del all_preds
    return dict(high_checks=exact, high_impossible=impossible, distinct_joint_checks=floating,
                max_absolute_discrepancy=discrepancy)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal-a", required=True)
    p.add_argument("--aggregate-a", required=True)
    print(check(**vars(p.parse_args())))
