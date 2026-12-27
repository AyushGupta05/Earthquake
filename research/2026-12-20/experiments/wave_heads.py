"""Shared CPU-only model constructors. No held-out target is an input."""
from __future__ import annotations

import numpy as np

FULL = ("mae", "rmse", "repeat", "tilt")
PART = ("mae", "rmse", "tilt")


def model(loss, seed, depth, iterations, rate, bootstrap=True):
    import catboost
    if catboost.__version__ != "1.2.8":
        raise RuntimeError("Use CatBoost 1.2.8")
    cls = catboost.CatBoostRanker if loss == "QueryRMSE" else catboost.CatBoostRegressor
    options = {} if bootstrap else {"bootstrap_type": "No"}
    return cls(loss_function=loss, random_seed=seed, depth=depth, iterations=iterations,
               learning_rate=rate, l2_leaf_reg=3., task_type="CPU", thread_count=1,
               allow_writing_files=False, verbose=False, **options)


def prices(y, w, threshold):
    """Normalize the treatment weights over E followed by P."""
    if (y.ndim != 1 or not len(y) or y.shape != w.shape or (w <= 0).any()
            or not np.isfinite(y).all() or not np.isfinite(w).all() or not np.isfinite(threshold)):
        raise ValueError("Invalid training rows")
    high = y >= threshold
    p = float(w[high].sum()/w.sum())
    factor = 1. + min(15., .025 / p) if p else 1.
    ww = w * np.where(high, factor, 1.)
    return (ww / ww.mean() if p else w.copy()), p, factor


def predict(m, x):
    ans = np.asarray(m.predict(x, thread_count=1), float)
    if ans.shape[0] != len(x) or not np.isfinite(ans).all():
        raise ValueError("Invalid predictions")
    return ans


def readout(x, y, w, threshold, test_batches, path, names=FULL, iterations=None):
    """Train on the supplied rows, then share each incoming test batch across heads."""
    if (x.ndim != 2 or len(x) != len(y) or not np.isfinite(x).all() or not names
            or not set(names) <= set(FULL + ("pilot",)) or len(set(names)) != len(names)):
        raise ValueError("Invalid readout")
    tilt, p, factor = prices(y, w, threshold)
    models = {}
    for key in names:
        seed = 4202 if key in ("repeat", "tilt") else 4201
        loss = "RMSE" if key == "rmse" else "MAE"
        depth, n, rate = (6, 192, .08) if key == "pilot" else (8, 512, .05)
        m = model(loss, seed, depth, n if iterations is None else iterations, rate)
        m.fit(x, y, sample_weight=tilt if key == "tilt" else w)
        models[key] = m
        if path is not None:
            m.save_model(str(path / f"model_{key}.cbm"))
    rows = {key: [] for key in names}
    for a in test_batches:
        if a.ndim != 2 or a.shape[1] != x.shape[1] or not np.isfinite(a).all():
            raise ValueError("Invalid query inputs")
        for key, m in models.items():
            rows[key].append(predict(m, a))
    preds = {k: np.concatenate(v) for k, v in rows.items()}
    if any(a.ndim != 1 or not len(a) for a in preds.values()):
        raise ValueError("Invalid forecast shape")
    return preds, dict(p=p, high=int(np.sum(y >= threshold)), n=len(y),
                       factor=factor, width=x.shape[1])


def with_means(forecasts):
    all_heads = dict(forecasts)
    if set(PART) <= forecasts.keys():
        common = forecasts["mae"] + forecasts["rmse"]
        all_heads["D"] = (common + forecasts["tilt"])/3.
        if "repeat" in forecasts:
            all_heads["C"] = (common + forecasts["repeat"])/3.
    return all_heads
