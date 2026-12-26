"""One scoring path for the historical predictions and their most important controls."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.stats import t as student

from experiments.decision import CUTOFF
from experiments.event_matches import CUT, exclusion
from experiments.exposure import outputs, dense_pair
from experiments.exposure_guard import profile, index_sizes
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata, summarize, event_avg
from experiments.paired import group_risk
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.scorecard import BOOK
from experiments.stress import both_preserved


LATER = {
    "P12": "Online correction with reserve", "P12_clip": "Spend available credit only",
    "P13": "Measured cost of ranked tables", "P13_split": "P13 with disjoint calibration",
    "P14": "Coverage-robust gate", "P14_split": "P14 with disjoint calibration",
    "P15": "Probe followed by the rank rule", "P16": "Probe on original mixture",
    "P2_margin_both": "P2 with rounding margin", "P3_margin_both": "P3 with rounding margin",
    "residual_protected": "Protected residual-zero student", "residual": "Residual-zero student",
    "weighted": "Tuned tail tilt", "ordinary_protected": "Ordinary student clipped to P11 ceiling",
}


def deletion_radius(delta, group, strict):
    """Minimum occupied groups whose removal reverses the required sign.

    The number of groups itself is a sentinel for no nonempty counterexample.
    Sort by total benefit. The denominator after removal is positive and therefore
    irrelevant. Sum suffixes, rather than subtracting nearly equal totals.
    """
    delta = np.asarray(delta, dtype=float)
    group = np.asarray(group)
    if (not len(delta) or not np.isfinite(delta).all() or delta.shape != group.shape
            or delta.ndim != 1 or group.min() < 0):
        raise ValueError("Need aligned, finite grouped differences")
    sizes = np.bincount(group)
    totals = np.bincount(group, weights=delta)[sizes > 0]
    remaining = np.cumsum(np.sort(totals)[::-1], dtype=np.longdouble)[::-1]
    failure = remaining >= 0 if strict else remaining > 0
    return int(np.flatnonzero(failure)[0]) if failure.any() else len(totals)


def component_p(delta, se, groups):
    """One-sided, fixed-fit jackknife t diagnostic. Degenerate cases are explicit."""
    if se == 0:
        return float(delta >= 0)
    if se < 0 or groups < 2 or not np.isfinite([delta, se]).all():
        raise ValueError("Invalid uncertainty information")
    return float(student.cdf(delta/se, groups-1))


def aliases(path, names):
    with np.load(path) as data:
        for name, key in names.items():
            if key not in data:
                if name == "P14_split":
                    continue
                raise ValueError(f"Missing {key} in {path}")
            yield name, data[key]


def methods(tag, root, full, extensions=()):
    """Iterate through models while holding only the main bank of forecasts in memory."""
    from experiments.quantile_rule import ceiling
    folder = root/tag
    pts = outputs(tag, root, full)
    ref = pts["mix"]
    t = CUTOFF[tag]
    pts["ordinary_protected"] = np.clip(pts["ordinary"], ref, ceiling(ref, t))
    for name in ("P2", "P3"):
        pts[name+"_margin_both"] = both_preserved(ref, pts[name], t)
    yield "mix", ref
    for name in list(pts):
        v = pts.pop(name)
        if name != "mix":
            yield name, v
    yield from aliases(folder/"students.npz", {k:k for k in ("residual", "residual_protected", "weighted")})
    yield from aliases(folder/"exposure_gate.npz", {"P14":"P14", "P14_split":"split_P14"})
    for group, file in (("P15", "probe"), ("P16", "single")):
        with np.load(folder/(file+".npz")) as data:
            for key in data.files:
                if key == "P11":
                    continue
                yield (key if key == group else group+"_"+key), data[key]
    for file in extensions:
        if not file.isidentifier():
            raise ValueError("Expected an additional prediction bank name")
        with np.load(folder/(file+".npz")) as data:
            np.testing.assert_array_equal(data["mix"], ref)
            for key in data.files:
                if key != "mix":
                    yield key, data[key]


def describe(name):
    if name in BOOK:
        return BOOK[name]
    if name=="P16":
        return 3,LATER[name]
    if name.startswith(("P15_", "P16_")):
        key = name.split("_", 1)
        return (3 if key[0] == "P16" else 15), key[0]+" with "+key[1].replace("_", " ")
    return 15, LATER.get(name, name.replace("_", " "))


def context(tag, root):
    src = tag.split("_")[0]
    y, fold, ev, seq = metadata(root/src, src, full=src!="ceed")
    with np.load(root/src/"meta.npz") as z:
        sta = z["station"].astype(int)
    with np.load(root/src/"overlap.npz") as z:
        zero = z["zero"].any(1)
        np.testing.assert_array_equal(fold, z["fold"])
    drop = exclusion(tag, root, list(CUT))
    suspect = drop["broad_other"] | drop["broad_fold"] | drop["waveform_cross"] | zero
    if src == "ceed":
        suspect |= drop["nonpositive_travel"]
    high = y >= CUTOFF[tag]
    pair = dense_pair(ev, sta)
    return dict(y=y, fold=fold, ev=ev, seq=seq, n=index_sizes(ev, fold), high=high,
                keep=~suspect, pair=pair, station=sta, all_events=np.unique(ev).size)


def average(delta, mask):
    return float(delta[mask].mean()) if mask.any() else np.nan


def record(tag, name, sec, a, r, ctx):
    t = CUTOFF[tag]
    y, ev, seq = (ctx[k] for k in ("y", "ev", "seq"))
    high, keep = ctx["high"], ctx["keep"]
    old, err = abs(y-r), abs(y-a)
    delta = err-old
    u = delta[high]
    stats = summarize(y, ev, seq, t, a, r)
    robust = profile(y, r, a, t, ctx["n"])
    band = cvar_band(err, old)
    p = [component_p(stats[k+"_delta"], stats[k+"_se"], stats[k+"_groups"]) for k in ("all", "high")]
    if not np.allclose([delta.mean(), u.mean()], [stats["all_delta"], stats["high_delta"]],
                       atol=1.e-11, rtol=1.e-9):
        raise ArithmeticError("Paired means disagree")
    ok = bool(delta.mean() <= 0. and u.mean() < 0.)
    up, down = (r<t)&(a>=t), (r>=t)&(a<t)
    bflip = (r>=t-.05) != (a>=t-.05)
    models, desc = describe(name)
    all_seq = group_risk(delta, seq)
    high_seq = group_risk(u, seq[high])
    near = (y >= t-1) & ~high
    tail_count = int(np.count_nonzero(high & keep))
    # Report true event means even if some records within an event have different labels.
    d_event = event_avg(delta, ev)
    return dict(catalogue=tag, historical=tag in THRESHOLDS, method=name, name=desc, models=models,
        threshold=t, seconds=sec, **stats, **robust, **band,
        point_pass=ok, family_pass=ok and stats["all_upper_family"]<=0. and stats["high_upper_family"]<0.,
        band_pass=ok and band["worst_d_CVaR"]<=0.,
        event_pass=d_event<=0. and stats["d_event_tail"]<0.,
        profile_pass=robust["worst_all"]<=0. and robust["worst_high"]<0.,
        leave_pass=stats["all_leave_max"]<=0. and stats["high_leave_max"]<0.,
        clean_pass=average(delta, keep)<=0. and average(delta, keep&high)<0.,
        clean_records=int(keep.sum()), clean_high=tail_count, clean_all_delta=average(delta, keep),
        clean_high_delta=average(delta, keep&high), all_p=p[0], high_p=p[1], conjunction_p=max(p),
        simultaneous_p=min(1., 30*max(p)), all_events=ctx["all_events"],
        all_effective=all_seq["n_eff"], high_effective=high_seq["n_eff"],
        all_ratio=all_seq["weight_ratio"], high_ratio=high_seq["weight_ratio"],
        all_remove=deletion_radius(delta, seq, False), high_remove=deletion_radius(u, seq[high], True),
        reference_MAE=old.mean(), reference_tail=old[high].mean(),
        pct_all=100*delta.mean()/old.mean(), pct_high=100*u.mean()/old[high].mean(),
        event_MAE=event_avg(err, ev), d_event_all=d_event,
        station_delta=event_avg(delta, ctx["station"]), pair_delta=event_avg(delta, ctx["pair"]),
        sequence_delta=all_seq["unweighted_delta"], sequence_high_delta=high_seq["unweighted_delta"],
        reference_non_tail=old[~high].mean(), d_MAE_low=average(delta, ~high),
        d_MAE_near=average(delta, near), d_M4=average(delta, y>=4), d_Tplus1=average(delta, y>=t+1),
        changed=(abs(a-r)>1.e-7).sum(), mean_up=np.maximum(a-r, 0.).mean(),
        mean_down=np.maximum(r-a, 0.).mean(), overall_harmed=(delta>1.e-7).sum(),
        overall_improved=(delta< -1.e-7).sum(), new_false=(up&~high).sum(), new_true=(up&high).sum(),
        lost_false=(down&~high).sum(), lost_true=(down&high).sum(), bin_changes=bflip.sum())


def compute(tag, root, dest, full, extensions=(), only_extra=False):
    ctx = context(tag, root)
    series = methods(tag, root, full, extensions)
    if only_extra:
        if not extensions:
            raise ValueError("Specify an extra bank")
        series = extra_only(tag, root, extensions)
    key, ref = next(series)
    if key != "mix" or ref.shape != (len(ctx["y"]), 3):
        raise ValueError("Missing reference")
    ref = ref.astype(float)
    rows = []
    def score(name, a):
        if a.shape != ref.shape or not np.isfinite(a).all():
            raise ValueError(f"Bad predictions for {name}")
        for j, sec in enumerate(DURATIONS):
            rows.append(record(tag, name, sec, a[:,j].astype(float), ref[:,j], ctx))
    if not only_extra:
        score(key, ref)
    for name, a in series:
        score(name, a)
        if len(rows)%30 == 0:
            print(tag, len(rows)//3, name, flush=True)
    table = pd.DataFrame(rows)
    if table.duplicated(["method","seconds"]).any():
        raise ValueError("Method name collision")
    suffix = ("_"+"_".join(extensions)) if only_extra else ("" if full else "_base")
    if not only_extra:
        orig = pd.read_csv(dest/f"scorecard_{tag}{suffix}.csv")
        ids = ["method", "seconds"]
        shared = orig.merge(table, on=ids, validate="1:1")
        if len(shared) != len(orig):
            raise ValueError("Missing earlier results")
        for k in ("d_MAE","d_tail","d_event_tail","d_event_all","worst_d_CVaR"):
            np.testing.assert_allclose(shared[k+"_x"], shared[k+"_y"], atol=1.e-12, rtol=1.e-8)
    table.to_csv(dest/f"ledger_{tag}{suffix}.csv", index=False, float_format="%.16g")
    print(tag, len(table)//3, "methods", flush=True)


def extra_only(tag, root, extensions):
    from experiments.replay import median
    folder = root/tag
    ref = median(np.load(folder/"mix_identity.npy", mmap_mode="r")).astype(float)
    yield "mix", ref
    for file in extensions:
        if not file.isidentifier():
            raise ValueError("Invalid prediction bank")
        with np.load(folder/(file+".npz")) as data:
            np.testing.assert_array_equal(data["mix"], ref)
            for key in data.files:
                if key != "mix":
                    yield key, data[key]


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+", choices=tuple(CUTOFF))
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--extra", nargs="+", default=())
    p.add_argument("--only-extra", action="store_true")
    a = p.parse_args()
    for tag in a.tags:
        compute(tag, a.root, a.dest, not a.base_only, a.extra, a.only_extra)
