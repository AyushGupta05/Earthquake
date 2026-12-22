"""P265. Fit only the step from the initial report to the cost-selected high proposal."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments import radial_fit as rf
from experiments.local_direction import snap
from experiments.shortfall_replay import interpolate


DIRECT = "P264_direct"
DESIGN = rf.TASKS[DIRECT].design
STARTS = ("pool", "raw", "rounded", "eighth", "half", "prior")
SIMPLE = ("start", "proposal", "mid", "least_squares", "absolute")


@dataclass(frozen=True)
class Setting:
    start: str = "quarter"
    uncertainty: str = "radial"
    gamma: float = 1.25
    separate: bool = False
    protect: str = "low"
    simple: str = ""

    def __post_init__(self):
        if self.start not in ("quarter", *STARTS) or self.simple not in ("", *SIMPLE):
            raise ValueError("Unknown scalar policy")
        self.program()

    def program(self):
        return rf.Task(DESIGN, self.protect, self.uncertainty, self.gamma, self.separate)


RULES = {
    DIRECT: Setting(),
    "nominal": Setting(uncertainty="nominal"),
    "hard": Setting(uncertainty="hard"),
    "equal": Setting(gamma=1.),
    "equal_nominal": Setting(gamma=1., uncertainty="nominal"),
    "equal_hard": Setting(gamma=1., uncertainty="hard"),
    "gamma110": Setting(gamma=1.1),
    "gamma150": Setting(gamma=1.5),
    "gamma200": Setting(gamma=2.),
    "separate": Setting(separate=True),
    "all": Setting(protect="all"),
    "nominal_all": Setting(protect="all", gamma=1., uncertainty="nominal"),
    **{"from_"+key:Setting(start=key) for key in STARTS},
    **{name:Setting(simple=name) for name in SIMPLE},
}


def endpoints(points, grid, key):
    if grid not in (0., 10., 100., 1000.) or key not in ("quarter", *STARTS):
        raise ValueError("Unexpected resolution or starting point")
    p, h = points["pool"], points["high"]
    if key in ("pool", "quarter", "prior"):
        b = points[key]
    elif key == "raw":
        b = interpolate(p, h, .25)
    else:
        step = {"rounded":0., "eighth":.125, "half":.5}[key]
        b = snap(interpolate(p, h, step), grid)
    if p.ndim != 1 or h.shape != p.shape or b.shape != p.shape or not np.isfinite([p, h, b]).all():
        raise ValueError("Misaligned or nonfinite forecasts")
    return b, h


def simple(b, h, y, w, name):
    if name in SIMPLE[:3]:
        return {"start":0., "proposal":1., "mid":.5}[name]
    if name not in SIMPLE[3:]:
        raise ValueError("Unknown ordinary line fit")
    d = h-b
    use = d != 0.
    if not use.any():
        return 0.
    if name == "least_squares":
        return float(np.clip(np.sum(w*d*(y-b))/np.sum(w*d**2), 0., 1.))
    # For absolute loss, the breakpoint on each nonconstant row is (y-b)/d,
    # with effective weight proportional to both sampling weight and |d|.
    residual = (y[use]-b[use])/d[use]
    mass = w[use]*abs(d[use])
    order = np.argsort(residual, kind="stable")
    total = np.cumsum(mass[order])
    middle = order[np.searchsorted(total, total[-1]*.5)]
    return float(np.clip(residual[middle], 0., 1.))


def issue(setting, points, grid, alpha):
    if not 0. <= alpha <= 1.:
        raise ValueError("Step outside the interval")
    b, h = endpoints(points, grid, setting.start)
    if setting.simple in ("start", "proposal"):
        return b if setting.simple == "start" else h
    return b+alpha*(h-b)


def estimate(setting, cal, y, event, group, w, t, grid):
    b, h = endpoints(cal, grid, setting.start)
    if (y.shape != b.shape or w.shape != y.shape or not np.isfinite([w, y]).all()
            or not np.all(w > 0.)):
        raise ValueError("Invalid calibration records")
    if setting.simple:
        alpha = simple(b, h, y, w, setting.simple)
        log = dict(anchor=setting.start, uncertainty="none", fallback=False)
    else:
        coef, log = rf.fit(setting.program(), dict(pool=cal["pool"], quarter=b, high=h),
                           y, event, group, w, t, grid)
        alpha = float(coef[0])
        log["anchor"] = setting.start
    delta = abs(issue(setting, cal, grid, alpha)-y)-abs(b-y)
    row = dict(**log, alpha=alpha, fit_delta=np.average(delta, weights=w),
               fit_high_contribution=np.average(delta*(y >= t), weights=w))
    return alpha, row
