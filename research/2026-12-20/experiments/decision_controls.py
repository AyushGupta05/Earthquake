"""Fitting-only, expanded and summary-input comparisons for the final study."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments import decision_models as mlp, decision_risk as risk, mean_stack as ms
from experiments.local_fit import digest_array
from experiments.mean_inputs import REPORTS


CAT = ("MAE", "RMSE")
CAT_NAMES = tuple("cat"+panel+obj for panel in ("Fit", "Expanded", "Summary") for obj in CAT)
NET_NAMES = tuple(panel+"_"+mode for panel in ("raw", "summary") for mode in mlp.LOSSES)
SEED_NAMES = tuple(k+"_"+str(s) for k in NET_NAMES for s in mlp.SEEDS)
NAMES = (*CAT_NAMES, *NET_NAMES, *SEED_NAMES, "residualZero", *risk.RULES)
SCORES = ("distance", "crps", "brier", "signed")
POINTS = (*REPORTS, "P248", "quarter", "ordinary", "unprojected", "P274",
          "P274_crps", "P274_brier", "P274_signed", "P268", "anchor", "up16")


@dataclass(frozen=True)
class Panel:
    """Native response units and training labels only. Group metadata is calibration-only."""
    fit_x: np.ndarray
    fit_y: np.ndarray
    cal_x: np.ndarray
    cal_y: np.ndarray
    test_x: np.ndarray
    w: np.ndarray
    group: np.ndarray
    t: float
    train: tuple
    held: tuple
    cal: dict
    test: dict

    def validate(self):
        nf, nc, nt = map(len, [self.fit_x, self.cal_x, self.test_x])
        if (min(nf, nc, nt) < 1 or self.fit_x.ndim != 2 or self.fit_y.shape != (nf,)
                or self.cal_x.shape != (nc, self.fit_x.shape[1])
                or self.test_x.shape != (nt, self.fit_x.shape[1])
                or self.w.shape != (nc,) or self.group.shape != (nc,) or self.cal_y.shape != (nc,)
                or not np.isfinite(self.t) or not (self.w > 0.).all()
                or not all(np.isfinite(x).all() for x in (self.fit_x, self.cal_x, self.test_x,
                                                          self.fit_y, self.cal_y, self.w))):
            raise ValueError("Invalid calibration, fitting or evaluation rows")
        for point, (b, x), n in ((self.cal, self.train, nc), (self.test, self.held, nt)):
            if (x.shape != (n, 50) or b.shape != (n,) or not np.isfinite(x).all()
                    or not np.isfinite(b).all() or any(point[k].shape != (n,)
                    or not np.isfinite(point[k]).all() for k in (*REPORTS, *risk.TILTS))):
                raise ValueError("Invalid stacked features")
            np.testing.assert_allclose(b, (point["pool"]+point["plain"])*.5, atol=2.e-9, rtol=1.e-12)


def cat(x, y, w, objective, test, iterations=512):
    import catboost
    if catboost.__version__ != "1.2.8":
        raise RuntimeError("The CatBoost release must match the protocol")
    # Keep the raw and summary MAE and RMSE models identical apart from the objective.
    model = catboost.CatBoostRegressor(
        loss_function=objective, random_seed=4201, depth=8, iterations=iterations,
        learning_rate=.05, l2_leaf_reg=3., task_type="CPU", thread_count=1,
        allow_writing_files=False, verbose=False)
    model.fit(x, y, sample_weight=w)
    out = [np.asarray(model.predict(v, thread_count=1), float) for v in test]
    if any(a.shape != (len(v),) or not np.isfinite(a).all() for a, v in zip(out, test, strict=True)):
        raise ArithmeticError("Invalid CatBoost forecasts")
    return out


def trees(panel, iterations=512):
    p = panel
    cal, test = {}, {}
    raw_w = np.ones(len(p.fit_y))
    extra_w = p.w/p.w.mean()
    full = np.vstack([p.fit_x, p.cal_x]), np.r_[p.fit_y, p.cal_y], np.r_[raw_w, extra_w]
    for loss in CAT:
        label = "catFit"+loss
        cal[label], test[label] = cat(p.fit_x, p.fit_y, raw_w, loss, [p.cal_x, p.test_x], iterations)
        test["catExpanded"+loss], = cat(*full, loss, [p.test_x], iterations)
        (res,) = cat(p.train[1], p.cal_y-p.train[0], p.w, loss, [p.held[1]], iterations)
        test["catSummary"+loss] = res+p.held[0]
    high = p.cal_y >= p.t
    response = np.where(high, p.cal_y-p.cal["plain"], 0.)
    residual = ms.fit(p.cal_x, response, p.w*np.where(high, 16., 1.))
    test["residualZero"] = p.test["plain"]+residual.predict(p.test_x)
    plans, logs = risk.choose({**p.cal, **cal}, p.cal_y, p.w, p.group, p.t)
    before = {**p.test, **test}
    for name, key in plans.items():
        test[name] = before[key]
    return test, logs


def nets(p, epochs=24):
    rows, results = [], {}
    for space, x, y, w, b, held, offset in (
        ("raw", p.fit_x, p.fit_y, np.ones(len(p.fit_y)), None, p.test_x, None),
        ("summary", p.train[1], p.cal_y, p.w, p.train[0], p.held[1], p.held[0])):
        for seed in mlp.SEEDS:
            data = mlp.sample(x, y, w, b, seed)
            for mode in mlp.LOSSES:
                model, scale = mlp.fit(data, mode, seed, epochs=epochs)
                name = space+"_"+mode
                out = mlp.predict(model, data, held, offset)
                results[name+"_"+str(seed)] = out
                rows.append(dict(method=name, seed=seed, n=len(y), rows=data.rows,
                                 sigma=scale, prediction=digest_array(out)))
        for mode in mlp.LOSSES:
            name = space+"_"+mode
            results[name] = np.mean([results[name+"_"+str(s)] for s in mlp.SEEDS], axis=0, dtype=float)
    return results, rows


def fit(panel, epochs=24, iterations=512):
    panel.validate()
    raw, risk_log = trees(panel, iterations)
    neural, fit_log = nets(panel, epochs)
    out = {**raw, **neural}
    if set(out) != set(NAMES) or any(
            v.shape != (len(panel.test_x),) or not np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("Missing or incomplete control")
    return {k:out[k] for k in NAMES}, dict(risk=risk_log, neural=fit_log)
