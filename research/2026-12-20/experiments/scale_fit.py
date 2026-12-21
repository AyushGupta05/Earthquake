"""P95. Calibration choices and fixed readouts of one station prefix."""
from dataclasses import dataclass

import numpy as np

from experiments.compact import preserve
from experiments.proximal import pairs
from experiments.scale_rule import Scale, fit


@dataclass(frozen=True)
class Design:
    step: float = .5
    sensitivity: float = 2.
    contamination: float = .05
    locked: bool = False

    def knots(self, t):
        if self.step == 0.:
            return np.array([-1., t, 10.])
        return np.linspace(-1., 10., 1+round(11./self.step))


CONFIG = {"P95": Design(), "locked": Design(locked=True),
          "no_charge": Design(contamination=0.), "charge10": Design(contamination=.1),
          "charge20": Design(contamination=.2), "stable": Design(sensitivity=1.),
          "sensitive": Design(sensitivity=4.), "fine": Design(step=.1),
          "coarse": Design(step=1.), "one_range": Design(step=0.),
          "one_fraction": Design(step=0., sensitivity=1.)}


def upper(r, v, t, locked=False):
    r, v = pairs(r, v)
    if not 4.05 < t < 10.:
        raise ValueError("Invalid high label")
    u = np.maximum(r, np.minimum(v, np.minimum(t, r+1.)))
    if locked:
        u = preserve(u, r, (3.95, 4., t-.05, t))
    return u


def fixed(r, v, t):
    r, v = pairs(r, v)
    u = upper(r, v, t)
    return dict(quarter=r+.25*(u-r), half=r+.5*(u-r), full=u)


def calibrate(r, v, y, w, t, name):
    """Fit only from calibration rows and recheck using actual outputs."""
    design = CONFIG[name]
    u = upper(r, v, t, design.locked)
    rule, logs = fit(r, u, y, w, design.knots(t), 1., design.sensitivity, design.contamination)
    pred = rule.predict(r, u)
    w, y = np.asarray(w, float), np.asarray(y, float)
    total = w.sum()
    checks = []
    for line in logs:
        l, h = line["left"], line["right"]
        a, b, z = [np.clip(x, l, h) for x in (r, pred, y)]
        move = np.sum(w*(b-a))
        delta = np.sum(w*(abs(b-z)-abs(a-z)))
        risk = (1.-rule.contamination)*delta+rule.contamination*move
        reference = [line["moved"], line["change"], line["worst"]]
        distance = float(np.max(abs(np.array(reference)-[move, delta, risk])))/total
        if not np.isfinite(distance) or distance > 1.e-11 or risk > 1.e-11*total:
            raise ArithmeticError("Live report does not reproduce the calibration criterion")
        checks.append({**line, "gap": distance, "live_bound": float(risk)/total})
    excess = np.sum(w*(abs(pred-y)-abs(r-y)))/total
    summary = dict(step=design.step, sensitivity=design.sensitivity, eps=design.contamination,
                   cells=len(logs), empty=sum(z["n"] == 0 for z in logs),
                   moved=int(np.sum(pred > r)), distance=np.sum(w*(pred-r))/total,
                   d_cal=excess, discrepancy=max(z["gap"] for z in checks),
                   worst=max(z["live_bound"] for z in checks))
    return rule, summary, checks


def restore(config, name, t):
    item = CONFIG[name]
    rule = Scale.restore(config)
    if ((rule.cap, rule.lipschitz, rule.contamination) != (1., item.sensitivity, item.contamination)
            or not np.array_equal(rule.knots, item.knots(t))):
        raise ValueError("Profile family differs from the registered configuration")
    return rule


def forecast(rule, r, v, t, name):
    return rule.predict(r, upper(r, v, t, CONFIG[name].locked))
