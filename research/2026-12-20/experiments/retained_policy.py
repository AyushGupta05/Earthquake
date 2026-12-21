"""P122. Fit a correction that keeps a common share of every high-label gain."""
from dataclasses import dataclass

import numpy as np

from experiments.proximal import HIGH, LOW, pairs
from experiments.retained import Curve, Design
from experiments.scale_fit import upper


@dataclass(frozen=True)
class Config:
    radius: float = .001
    limit: float = 1.
    locked: bool = True

    def grid(self):
        return self.limit*np.linspace(0., 1., 257)**2


CONFIG = {"P122": Config(), "zero_radius": Config(radius=0.),
          "radius10": Config(radius=.01), "short": Config(limit=.25),
          "unlocked": Config(locked=False)}
EXTRA = ("accuracy", "flat", "flat_accuracy")
FIXED = ("half", "whole", "cap25")
FITTED = (*CONFIG, *EXTRA)


def endpoint(r, v, t, config):
    u = upper(r, v, t, config.locked)
    return np.minimum(u, r+config.limit)


def opportunity(r, v, t, config):
    return np.minimum(config.limit, endpoint(r, v, t, config)-r)


def train(r, v, y, w, t):
    r, v = pairs(r, v)
    y = np.asarray(y, float)
    if y.shape != r.shape:
        raise ValueError("Mismatched calibration labels")
    profiles, log = {}, []
    for key, config in CONFIG.items():
        x = config.grid()
        lo, hi = [opportunity(r, np.clip(v+a, LOW, HIGH), t, config)
                  for a in (-config.radius, config.radius)]
        design = Design(x, lo, hi, y-r, w)
        ans = design.fit()
        profiles[key] = ans.balanced
        if key == "P122":
            rate, f, gain = design.flat()
            profiles.update(accuracy=ans.accuracy, flat=Curve(x, f*x), flat_accuracy=Curve(x, rate*x))
        if (ans.balanced.floor < ans.fraction_low-1.e-12
                or ans.risk+ans.gain_high*ans.fraction_low > 1.e-10):
            raise ArithmeticError("Profile violates its calibration bound")
        log.append(dict(method=key, radius=config.radius, limit=config.limit, locked=config.locked,
                        gain_lower=ans.gain_low, gain_upper=ans.gain_high, rounding=design.rounding,
                        fraction=ans.fraction_low, upper_fraction=ans.fraction_high,
                        guaranteed=ans.balanced.floor, gain=-ans.risk, cuts=ans.cuts,
                        rounds=ans.rounds, degenerate=ans.degenerate, cells=design.g,
                        flat_best=rate if key == "P122" else np.nan,
                        flat_balanced=f if key == "P122" else np.nan,
                        flat_gain=gain if key == "P122" else np.nan))
    return profiles, log


def restore(data, identity, threshold):
    if (data["identity"] != identity or data["threshold"] != threshold or
            set(data["profiles"]) != set(FITTED)):
        raise ValueError("Unrecognized profile, parent or threshold")
    profiles = {key: Curve(**state) for key, state in data["profiles"].items()}
    for key, op in profiles.items():
        config = CONFIG.get(key, CONFIG["P122"])
        if not np.array_equal(op.x, config.grid()):
            raise ValueError("Unexpected profile grid")
    return profiles


def apply(profiles, r, v, t):
    """Use one station estimate and one proposal. No label or event identifier."""
    if set(profiles) != set(FITTED):
        raise ValueError("Incomplete set of profiles")
    r, v = pairs(r, v)
    ends = {key: endpoint(r, v, t, cfg) for key, cfg in CONFIG.items()
            if key in ("P122", "unlocked", "short")}
    u = ends["P122"]
    q = dict(half=np.clip(r+.5*(u-r), r, u), whole=u, cap25=ends["short"])
    for name, op in profiles.items():
        cap = ends.get(name, u)
        d = np.minimum(op.x[-1], cap-r)
        q[name] = np.clip(r+op(d), r, cap)
        if np.any(q[name]-r < op.floor*(cap-r)-2.e-12):
            raise ArithmeticError("Lost the individual improvement floor")
    for key, f in q.items():
        if (not np.isfinite(f).all() or (f < r).any() or
                (f > np.maximum(t, r)).any() or (f > ends.get(key, u)).any()):
            raise ArithmeticError("Unsafe upward step")
        if key != "unlocked" and any(np.any((r >= a) != (f >= a)) for a in (3.95, 4., t-.05, t)):
            raise ArithmeticError("Forbidden threshold crossing")
    return q
