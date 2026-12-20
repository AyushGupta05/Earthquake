"""Execute protocol-01 and fair controls using recovered out-of-fold posteriors."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.metrics import metadata, table_for
from experiments.replay import THRESHOLDS, DURATIONS, median
from experiments.screen import HEADS, read
from experiments.projection import UniformBins, prior_from_train, project, preserve_alert


def tilt(cdf, t, ratio):
    """Exact Bayes act for absolute error with an upweighting above the cutoff."""
    f = cdf.prob(t-.05)
    z = .5*(f+ratio*(1-f))
    level = np.where(z <= f, z, f+(z-f)/ratio)
    return cdf.quantile(level)


def compare(p, t, prior):
    n = p["mix"].shape[0]
    if any(v.shape != (n, 3, 101) for v in p.values()):
        raise ValueError("Wrong grid")
    pt = {key: median(v).reshape(-1).astype(float) for key, v in p.items()}
    ref = pt["mix"]
    pt["point_mean"] = np.mean(list(pt.values()), axis=0)
    pool = UniformBins(np.mean([v.reshape(-1, 101) for v in p.values()], axis=0, dtype=float))
    pt["pool"] = med = pool.quantile(.5)
    pt["pool_mean"] = np.einsum("ij,j->i", pool.p, np.linspace(-.5, 9.5, 101))
    pt["pool_tilt2"] = tilt(pool, t, 2)
    pt["mix_tilt2"] = tilt(UniformBins(p["mix"].reshape(-1, 101)), t, 2)
    prob = np.clip(1-pool.prob(t-.05), 0, 1)
    share = prob/(prob+prior.repeat(3))
    fixed = project(pool, ref, t, share, .06)
    pt["P1_raw"] = fixed.point
    pt["P1"] = preserve_alert(ref, fixed.point)
    clip = lambda a: np.clip(a, ref, np.maximum(t, ref))
    controls = dict(cost_min=fixed.minimum, full_budget=project(pool, ref, t, 1., .06).point,
                    pool_up=clip(med), pool_half_up=clip(.5*(med+ref)),
                    adaptive_q=clip(pool.quantile(.44+.06*share)),
                    eqdgr_half_up=clip(.5*(pt["eqdgr"]+ref)),
                    eqdgr_up=clip(pt["eqdgr"]), pool_tilt2_up=clip(pt["pool_tilt2"]))
    for name, value in controls.items():
        pt[name] = preserve_alert(ref, value)
    guaranteed = np.where(pt["P1"] == ref, 0., fixed.bound)
    if (np.any(guaranteed > 1.e-8) or np.any(pt["P1"] < ref)
            or np.any(pt["P1"] > np.maximum(t, ref))
            or np.any((pt["P1"] >= 3.95) != (ref >= 3.95))):
        raise ValueError("Broken constraint")
    return {k: v.reshape(n, 3) for k, v in pt.items()}, guaranteed.reshape(n, 3)


def original(cat, study):
    results = study / "results"
    prefix = "" if cat == "instance" else cat + "_"
    files = [prefix+"eval_ens3.json"]
    files += {"geofon": ["geofon_eval_dist_ens3.json"], "instance": ["eval_eqdgr_combo.json", "eval_e20_ens3.json"],
              "stead": ["stead_eval_ens3_prior.json"]}.get(cat, [])
    cohorts = {}
    for path in files:
        data = json.loads((results / path).read_text())
        for h in HEADS:
            key = "+".join([h+"_nll"+s for s in ("", "_s2", "_s3")])
            if key not in data["arms"] or h in cohorts:
                continue
            cohorts[h] = (path, data["arms"][key])
    return cohorts


def compare_archive(cat, results, study):
    out = []
    for h, (path, arms) in original(cat, study).items():
        for sec in DURATIONS:
            old = arms[f"{sec}s"]["median_action"]
            row = results[(results.method == h) & (results.seconds == sec)].iloc[0]
            out.append(dict(catalogue=cat, seconds=sec, method=h, source=path,
                            saved_all=old["MAE"], saved_high=old[f"M>={THRESHOLDS[cat]}_MAE"],
                            local_all=row.MAE, local_high=row.tail_MAE))
    frame = pd.DataFrame(out)
    frame["difference_all"] = frame.local_all-frame.saved_all
    frame["difference_high"] = frame.local_high-frame.saved_high
    return frame


def evaluate(folder, cat, dest, study):
    y, fold, ev, group = metadata(folder, cat)
    p = read(folder)
    t = THRESHOLDS[cat]
    prior = prior_from_train(y, fold, t)
    outputs = {}
    bound = np.empty((len(y), 3))
    for j in range(0, len(y), 8192):
        ix = slice(j, j+8192)
        pts, bound[ix] = compare({h: p[h][ix] for h in HEADS}, t, prior[ix])
        for k, a in pts.items():
            if k not in outputs:
                outputs[k] = np.empty((len(y), 3))
            outputs[k][ix] = a
    np.savez(folder / "actions.npz", **outputs, predicted_bound=bound)
    print(cat, "computing metrics", flush=True)
    scores = table_for(cat, outputs, y, ev, group)
    if (scores[scores.method == "P1"].tail_harmed != 0).any():
        raise ValueError("Tail projection failure")
    scores.loc[scores.method == "P1", "model_based_bound"] = bound.mean(0)
    scores.to_csv(dest / f"comparison_{cat}.csv", index=False, float_format="%.12g")
    match = compare_archive(cat, scores, study)
    match.to_csv(dest / f"reproduction_{cat}.csv", index=False, float_format="%.12g")
    print("Largest archive gap", match[["difference_all", "difference_high"]].abs().max().to_dict())
    print(scores.loc[scores.method == "P1", ["seconds", "d_MAE", "d_tail", "CVaR95", "alert_flips",
                                                "all_upper", "high_upper", "high_wins", "model_based_bound"]])
    if (match.difference_all.abs() > .002).any() or (match.difference_high.abs() > .015).any():
        raise ValueError("Recheck the local reconstruction before interpreting these results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("catalogues", choices=THRESHOLDS, nargs="+")
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--dest", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    for cat in args.catalogues:
        evaluate(args.root / cat, cat, args.dest, args.study)
