"""P188-189. Keep the individual factors for the same tests and same menu."""
import math

import numpy as np
from scipy.special import logsumexp

from experiments import resolvent as theory
from experiments import resolvent_native as native
from experiments.evidence_switch import other_products
from experiments.leave_gains import mask_data
from experiments.predictable_gains import ODDS, auxiliary, group_sum
from experiments.restart_gains import center
from experiments.switch_gains import Panel as Previous, products


NEW = ("P188", "P188_late", "P188_norm", "P188_small", "P188_unit", "P188_cdf",
       "P188_half_mask", "P188_mask", "P188_gain", "P188_current", "P188_raw", "P188_mid")
RETAIN = ("P184", "P184_zero", "P177_product", "P177", "P153", "P153_quarter",
          "P177_quarter", "P177_half", "P172", "P153_constant", "direct", "model")
METHODS = (*NEW, *RETAIN)


def adjustment(n):
    return theory.grid(n-1).adjustment if n > 1 else 1.


def shares(factors, cdf, high):
    """The last three controls have no general quarter-budget guarantee."""
    a, complete = native.integrate(factors)
    aux, _ = native.integrate(cdf)
    mid, _ = native.integrate(factors, midpoint=True)
    n, size = a.shape
    count = len(ODDS) if high else 0
    if len(aux) != n or size <= count:
        raise ValueError("Missing tests")
    adjust = adjustment(n)
    # Any one capped entry saturates even the smallest nonzero contribution.
    if native.CAP*.0625*min(adjust, adjustment(n+1)) < 2*max(size, aux.shape[1]):
        raise ValueError("Increase integral cap for this bank")
    quarter = .25*adjust
    gain = a[:, :size-count].mean(1)
    mask = a[:, -count:].mean(1) if count else gain
    mean = a.mean(1)
    raw = logsumexp(other_products(factors), axis=1)-math.log(4.*size)
    result = {
        "P188": quarter*mean,
        "P188_late": np.minimum(1., quarter*a).mean(1),
        "P188_norm": np.sqrt(np.sum(np.minimum(1., quarter*a/size)**2, axis=1)),
        "P188_small": .0625*adjust*mean, "P188_unit": adjust*mean,
        "P188_cdf": quarter*aux.mean(1), "P188_half_mask": quarter*.5*(gain+mask),
        "P188_mask": quarter*mask, "P188_gain": quarter*gain,
        "P188_current": np.full(n, .25*adjustment(n+1)*complete.mean()),
        "P188_raw": np.exp(np.minimum(0., raw)), "P188_mid": .25*mid.mean(1),
    }
    if set(result) != set(NEW) or not np.isfinite(list(result.values())).all():
        raise ArithmeticError("Incomplete switch")
    return {k:np.minimum(1., v) for k, v in result.items()}


class Panel(Previous):
    def part(self, ix):
        return Panel(self.source.part(ix))

    def apply(self, q, y, t, groups, weights, seed):
        old, old_log = super().apply(q, y, t, groups, weights, seed)
        result = {k:old[k] for k in RETAIN}
        for key in NEW:
            result[key] = np.zeros_like(result["model"])

        q, y, w = (np.asarray(a, float) for a in (q, y, weights))
        w = w/w.sum()
        _, labels = np.unique(groups, return_inverse=True)
        loss = np.abs(q-y[:, None])
        gain = center(loss[:, [0]]-loss)
        above = y >= t
        for j, info in enumerate(old_log):
            args = (self.source.observed, self.source.supplied[:, j], above,
                    self.prior.tail, labels, w, bool(j))
            bank = mask_data(*args, local=True)
            np.testing.assert_allclose(other_products(bank), products(*args)[0],
                                       atol=1.e-11, rtol=1.e-11)
            cdf = np.exp(auxiliary(self.prior.cdf, self.prior.tail, above,
                                   bool(j), labels, w))
            estimates = shares(bank, cdf, bool(j))
            obs = group_sum(w[:, None]*(gain*above[:, None] if j else gain), labels)
            model = group_sum(w[:, None]*center(self.prior.expected[:, j]), labels)
            for key, value in estimates.items():
                score = model.sum(0)+np.einsum("i,ij->j", value, obs-model)
                result[key][j] = score-score[0]
                info[key+"_share"] = value.mean()
                info[key+"_full"] = (value == 1.).mean()

        if set(result) != set(METHODS) or not np.isfinite(list(result.values())).all():
            raise ArithmeticError("Invalid switch estimates")
        return result, old_log
