"""P184-185. Compare evidence thresholds for differences of absolute losses."""
from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp

from experiments import evidence_switch as switch
from experiments import power_rule
from experiments.leave_gains import Panel as Previous, mask_data
from experiments.leave_out import RIDGE, evidence, omit, ratio
from experiments.predictable import norms
from experiments.predictable_gains import auxiliary, group_sum
from experiments.restart_gains import center

POWER = {"P182_half": .5, "P182_three": .75, "P182": 1., "P182_fast": 1.5}
SHARES = ("P184", "P184_zero", "P184_neutral", "P184_max", "P184_small", "P184_unit",
          "P184_cdf", "P184_naive", "P184_current", "P177_product", "P177",
          *POWER, "P182_smooth", "P182_guard")
BASE = {"direct": "direct", "model": "model", "P153": "P153", "P153_quarter": "P153_quarter",
        "half": "P177_half", "quarter": "P177_quarter", "main": "P172"}
METHODS = (*SHARES, *BASE.values(), "P153_constant")


def products(u, p, above, tail, labels, w, high):
    """Add a singleton with test factors one to get full-panel test products too."""
    count = int(labels.max())+1
    neutral = np.full((1, u.shape[1]), .5)
    bank = mask_data(np.vstack([u, neutral]), np.vstack([p, neutral]),
                     np.append(above, True), np.append(tail, 1.), np.append(labels, count),
                     np.append(w, 1.), high)
    if not np.isfinite(bank).all():
        raise ArithmeticError("These odds should always produce positive finite factors")
    return bank[:-1], bank[-1]


def measured_shares(logs, full, extra, observed, model, envelope):
    """The two diagnostic weights naive and current have no guarantee."""
    n, size = logs.shape
    if (full.shape != (size,) or len(extra) != n or len(observed) != n
            or observed.shape != model.shape or envelope.shape != (n,)):
        raise ValueError("Misaligned product and observation tables")
    ordinary = switch.combined(logs)
    zero = switch.combined(logs, zero=True)
    # At a uniform allocation, the nominal per-factor thresholds are the same.
    np.testing.assert_allclose(zero, switch.averaged(logs), rtol=1.e-10, atol=1.e-12)
    neutral = switch.combined(np.zeros_like(logs))
    too_early = (np.full(1, .5) if n == 1 else
                 switch.calibrate(n-1)(logsumexp(logs, axis=1)-math.log(size)))
    current = switch.calibrate(n, .25/size)(full)
    shares = {
        "P184": ordinary, "P184_zero": zero, "P184_neutral": neutral,
        "P184_max": switch.combined(logs, maximum=True),
        "P184_small": switch.combined(logs, .0625), "P184_unit": switch.combined(logs, 1.),
        "P184_cdf": switch.combined(extra), "P184_naive": too_early,
        "P184_current": np.full(n, min(1., np.linalg.norm(current))),
        "P177_product": evidence(logs),
    }

    # One envelope holds for all possible outcome vectors, conditional on the design.
    bound = np.max(envelope+norms(model))
    gap = observed-model
    norm = norms(omit(gap))
    s = omit(np.einsum("ij,ij->i", gap, gap))
    shares["P177"] = ratio(math.sqrt(.125)*norm, np.sqrt(s+RIDGE*bound*bound))
    scale = bound or 1.
    for name, power in POWER.items():
        wt = power_rule.weights(norm/scale, s/(scale*scale), power, .25)
        shares[name] = wt["combined"]
        if name == "P182":
            shares["P182_guard"] = wt["guard"]
            shares["P182_smooth"] = wt["smooth"]
    if (set(shares) != set(SHARES) or
            any(a.shape != (n,) or not np.all((a >= 0.) & (a <= 1.)) for a in shares.values())):
        raise ArithmeticError("Missing or invalid measured share")
    return shares


class Panel:
    def __init__(self, source):
        self.source = source
        self.prior = source.prior

    @classmethod
    def from_bins(cls, f, q, y, t):
        return cls(Previous.from_bins(f, q, y, t))

    def part(self, ix):
        return Panel(self.source.part(ix))

    def apply(self, q, y, t, groups, weights, seed):
        earlier, _ = self.source.baseline.apply(q, y, t, groups, weights, seed)
        result = {name: earlier[key] for key, name in BASE.items()}
        q, y, w = (np.asarray(obj, dtype=float) for obj in (q, y, weights))
        w = w/w.sum()
        keys, labels = np.unique(groups, return_inverse=True)
        n = len(keys)
        result["P153_constant"] = result["model"]+(result["direct"]-result["model"])*np.sqrt(1./n)
        for method in SHARES:
            result[method] = np.zeros_like(result["model"])
        above = y >= t
        envelope = group_sum(w*norms(center(q-q[:, [0]])), labels)
        loss = np.abs(q-y[:, None])
        gain = center(loss[:, [0]]-loss)
        log = []
        for j, endpoint in enumerate(("all", "high")):
            obs = group_sum(w[:, None]*(gain*above[:, None] if j else gain), labels)
            given = group_sum(w[:, None]*center(self.prior.expected[:, j]), labels)
            logs, full = products(self.source.observed, self.source.supplied[:, j], above,
                                  self.prior.tail, labels, w, bool(j))
            other = omit(auxiliary(self.prior.cdf, self.prior.tail, above, bool(j), labels, w))
            shares = measured_shares(logs, full, other, obs, given, envelope)
            info = dict(endpoint=endpoint, groups=n, tests=logs.shape[1])
            for key, value in shares.items():
                score = given.sum(0)+np.einsum("i,ij->j", value, obs-given)
                result[key][j] = score-score[0]
                info[key+"_share"] = value.mean()
                info[key+"_full"] = (value == 1.).mean()
            log.append(info)
        if set(result) != set(METHODS) or not np.isfinite(list(result.values())).all():
            raise ArithmeticError("Invalid switch estimates")
        return result, log
