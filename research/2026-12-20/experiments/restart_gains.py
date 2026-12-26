"""P172-174. Use the menu variance bound in a restartable group correction."""
from dataclasses import dataclass

import numpy as np

from experiments.predictable import norms, permutations
from experiments.predictable_gains import Design, group_sum
from experiments.restart import RULES, VARIANCES
from experiments.restart_core import DIAGNOSTICS, menu_variance, scan

BASE = ("direct", "model", "quarter", "half", "plugin", "P153", "P153_quarter")
NAMES = (*RULES, "first", *BASE)


def center(a):
    return a-a.mean(axis=1, keepdims=True)


@dataclass
class Panel:
    prior: Design
    dispersion: np.ndarray

    @classmethod
    def from_bins(cls, f, q, y, t):
        model = Design.from_bins(f, q, y, t)
        return cls(model, menu_variance(f, q, t, model.expected))

    def part(self, ix):
        return Panel(self.prior.part(ix), self.dispersion[ix])

    def apply(self, q, y, t, groups, weights, seed):
        # Include the original P153 implementation for matched controls.
        # Only those controls use a CDF or a bet at the observed label.
        prev, _ = self.prior.apply(q, y, t, groups, weights, seed)
        results = dict(direct=prev["direct"], model=prev["model"],
                       half=prev["half"], plugin=prev["plugin"],
                       quarter=.75*prev["model"]+.25*prev["direct"],
                       P153=prev["main"], P153_quarter=prev["quarter"])
        if (self.dispersion.shape != (len(y), 2, 2)
                or not np.isfinite(self.dispersion).all() or self.dispersion.min() < 0.):
            raise ValueError("Check the per-record dispersion estimates")
        q, y, w = (np.asarray(a, float) for a in (q, y, weights))
        w = w/w.sum()
        values, labels = np.unique(groups, return_inverse=True)
        order = permutations(len(values), seed)
        # Center slopes and outcomes on the full action list, keeping repeats.
        gap = norms(center(q-q[:, [0]]))
        envelope = group_sum(w*gap, labels)
        bound = envelope.max()
        loss = np.abs(q-y[:, None])
        gain = center(loss[:, [0]]-loss)
        for key in (*RULES, "first"):
            results[key] = np.zeros((2, q.shape[1]))
        logs = []
        for j, endpoint in enumerate(("all", "high")):
            mask = (y >= t) if j else np.ones(len(y))
            prob = self.prior.tail if j else np.ones(len(y))
            observed = group_sum((w*mask)[:, None]*gain, labels)
            h = center(self.prior.expected[:, j])
            model = group_sum(w[:, None]*h, labels)
            row_variance = prob*gap**2-norms(h)**2
            if np.any(self.dispersion[:, j, 0] > row_variance+2.e-9*(1.+gap**2)):
                raise ArithmeticError("Menu support exceeds the record envelope")

            def grouped(v):
                return group_sum(w*np.sqrt(np.maximum(v, 0.)), labels)**2

            coarse = np.maximum(envelope**2-norms(model)**2, 0.)
            var = np.column_stack((grouped(self.dispersion[:, j, 0]), coarse,
                                   grouped(row_variance), grouped(self.dispersion[:, j, 1])))
            if np.any(var[:, 2] > coarse+2.e-11*(1.+envelope**2)):
                raise ArithmeticError("Record bound exceeds the group bound")
            # The degenerate case has zero gains and exactly zero corrections.
            scale = bound if bound else 1.
            if not bound and (np.any(observed) or np.any(model)):
                raise ArithmeticError("Nonzero gains at a constant menu")
            out, stats = scan(observed/scale, model/scale, var/(scale*scale), order)
            relative = (out-out[:, :, [0]])*scale
            for key, mean in zip(RULES, relative.mean(0)):
                results[key][j] = mean
            results["first"][j] = relative[0, 0]
            for key, col in (("direct", observed), ("model", model)):
                total = col.sum(0)
                np.testing.assert_allclose(results[key][j], total-total[0],
                                           atol=1.e-10, rtol=1.e-9)
            diag = {f"{rule}_{k}": z for rule, row in zip(RULES, stats.mean(0))
                    for k, z in zip(DIAGNOSTICS, row)}
            variances = {"v_"+k: v for k, v in zip(VARIANCES, var.sum(0))}
            logs.append(dict(endpoint=endpoint, groups=len(values), bound=bound,
                             discrepancy=norms((observed-model).sum(0)),
                             energy=np.sum((observed/scale)**2),
                             order_mse=np.mean(np.var(relative[:, 0], axis=0)),
                             **variances, **diag))
        if set(results) != set(NAMES) or not np.isfinite(list(results.values())).all():
            raise ArithmeticError("Incomplete or nonfinite comparisons")
        return results, logs
