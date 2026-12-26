"""P99. Explicit roles for matched mixtures of three or five networks."""
import numpy as np

from experiments.compact import Epoch, fit_epoch
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.useful_vote import movement, share


# (reference histogram, last or swapped specialist)
LAYOUTS = {"ABE": ("A", "E"), "ADC": ("A", "D"),
           "ABCDE": ("ABC", "E"), "ABCFG": ("ABC", "G")}


def configurations(scale):
    if scale not in ("archive", "pilot", "full"):
        raise ValueError("Unknown execution scale")
    return tuple(key for key in LAYOUTS if scale != "archive" or key != "ABCFG")


def combine(mass, members, single=False):
    if not members or len(members) != len(set(members)):
        raise ValueError("Choose distinct networks")
    arrays = [mass[k] for k in members]
    if any(v.shape != arrays[0].shape or v.ndim != 2 or v.shape[1] != 101
           or not len(v) or v.dtype != np.float32 for v in arrays):
        raise ValueError("Expected single-precision network outputs at one deadline")
    return np.mean(arrays, axis=0, dtype=np.float32 if single else np.float64).astype("f4")


def inputs(name, mass):
    if name not in LAYOUTS or set(name) != set(mass):
        raise ValueError("Use just the named networks")
    source, expert = LAYOUTS[name]
    if any((v < 0.).any() or not np.isfinite(v).all() or (v.sum(1) <= 0.).any()
           for v in mass.values()):
        raise ValueError("Incomplete member posterior")
    result = combine(mass, name)
    return result, median(combine(mass, source, True)), median(mass[expert])


def fit(tag, k, name, data, y, weights, seq, event, sites, station, spec, wave):
    t = THRESHOLDS[tag]
    n = len(y)
    if (k not in range(5) or name not in LAYOUTS or set(data) != set(name) or not n
            or any(v.shape != (n, 3, 101) for v in data.values())
            or any(v.shape != (n,) for v in (y, weights, seq, event, sites))
            or any(len(v) != n for v in (station, spec, wave))):
        raise ValueError("Every field must be restricted to the same panel")
    states, centers, specialists = {}, [], []
    for j, d in enumerate(DURATIONS):
        p, r, e = inputs(name, {a: data[a][:, j] for a in name})
        states[str(d)], center = fit_epoch(t, p, r, y, weights, seq, event, sites,
                                           station, spec[:, j], wave[:, j])
        centers.append(center)
        specialists.append(e)
    good, length = movement(y, weights, np.column_stack(centers),
                            np.column_stack(specialists), t)
    return dict(protocol=99, tag=tag, fold=k, members=name, roles=list(LAYOUTS[name]),
                seconds=states, g=float(share(good.sum(), length.sum())))


class Rule:
    def __init__(self, info, tag, k, name, fast=False):
        if (name not in LAYOUTS or (info["protocol"], info["tag"], info["fold"], info["members"])
                != (99, tag, k, name) or info["roles"] != list(LAYOUTS[name])
                or not 0. <= info["g"] <= 1.):
            raise ValueError("Different matched configuration")
        self.name, self.g = name, info["g"]
        self.epochs = {d: Epoch(THRESHOLDS[tag], info["seconds"][str(d)], fast)
                       for d in DURATIONS}

    def predict(self, mass, d, station, spec, wave, sites):
        name = self.name
        p, r, _ = inputs(name, mass)
        x = self.epochs[d].estimate(p, r, station, spec, wave, sites, self.g, True)
        result = {name: x["P58"], name+"_pool": median(p)}
        if len(name) == 5:
            result[name+"_mean"] = np.mean([median(mass[k]) for k in name], axis=0, dtype=float)
        return result


def with_deadlines(points):
    result = dict(points)
    for key in ("ABE", "ADC"):
        old, new = points[key+"_pool"], points[key]
        if (old.ndim != 2 or old.shape != new.shape or old.shape[1] != 3
                or not np.isfinite([old, new]).all()):
            raise ValueError("Expected three deadlines for each forecast")
        result[key+"_time"] = old+np.sqrt(np.asarray(DURATIONS)/5.)*(new-old)
    return result
