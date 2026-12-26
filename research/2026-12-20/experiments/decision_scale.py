"""Supplementary full-scale P248, P274 and ordinary controls on existing P67 states."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import re
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from experiments import decision_controls as ctl, decision_earth as earth, decision_store as store
from experiments import decision_verify as dv, distance_evaluation as de, distance_score as ds
from experiments import fresh_score, fresh_split, mean_inputs as mi, mean_stack as ms
from experiments import tree_reference as tr
from experiments.local_fit import digest_array
from experiments.metrics import metadata
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id


STAGE = "scale"
TAGS = ("geofon", "chile")
FULL = {
    "geofon": ("fresh", "serve-full/grid/full/matched/geofon/geofon",
               "f123c49974d5ff69b11e334f95301e34e1bad9ff04d15467580fd03058226a72"),
    "chile": ("reproduction/checkpoints", "serve-chile/grid/full/primary/chile/chile",
              "01d80eda5dbe6066336f1a9a4a36ba7eb6c50198ab6ac115b507726477159a28"),
}
PILOT = ("fresh", "serve-check/grid/pilot/matched/geofon-chile-instance-stead-cwa/geofon",
         "0e66445b7e72bb899b7ac151d748dca7ccac89a8a14ad73a098f3757ca2c686d")
ORIGINAL = {"P248":"P248", "quarter":"P248_quarter", "unprojected":"P248_plain",
            "ordinary":"P248_ordinary", "eqdgr":"eqdgr"}
RAW = (*tr.MODELS, "catFitMAE", "catFitRMSE", "catExpandedMAE", "catExpandedRMSE", "residualZero")
PROOF = store.DEST/"scale_pilot.json"
LEDGER = store.DEST/"scale_sources.json"
LEDGER_SHA = "09360a192a5a3f9d9c4f4a7db7109082eaff175042f5dbb00787b74e90e74a66"


def methods(tag):
    if tag not in TAGS:
        raise ValueError("No full states for this catalogue")
    extra = ("free15",) if tag == "geofon" else ()
    return (*ctl.POINTS, *ctl.CAT_NAMES, "residualZero", *ctl.risk.RULES, "eqdgr", *extra)


def validate_roles(role, fold, event, group):
    trn, cal, test = role.train, role.panel, role.test
    np.testing.assert_array_equal(test, np.flatnonzero(fold == role.testfold))
    if (not np.all(fold[cal] == role.calfold) or role.testfold == role.calfold
            or np.isin(fold[trn], [role.testfold, role.calfold]).any()):
        raise ValueError("Wrong training or calibration fold")
    for ids in (event, group):
        if np.intersect1d(ids[trn], ids[role.output()]).size or np.intersect1d(ids[cal], ids[test]).size:
            raise ValueError("Overlap in events or sequences")


def sources(root, tag, pilot=False):
    if pilot and tag != "geofon":
        raise ValueError("Use GEOFON for the pilot replay")
    scale = "pilot" if pilot else "full"
    base, loc, pin = PILOT if pilot else FULL[tag]
    trained, folder = root/base/scale/tag, root/loc
    roles, _, _ = fresh_split.prepare(root, tag, scale)
    uid = fresh_score.check(trained, tag, scale, roles, root/tag)
    manifest = folder/"status.json"
    saved = dv.read(manifest)
    y, fold, event, group = metadata(root/tag, tag)
    if (file_id(manifest) != pin or not saved["complete"] or saved["tag"] != tag
            or saved["run"] != uid or saved["rows"] != len(y) or saved["scale"] != scale
            or saved["predictions"] != file_id(folder/"points.npz")):
        raise ValueError("Changed primary comparison or training roles")
    for role in roles:
        validate_roles(role, fold, event, group)
    with np.load(folder/"points.npz", allow_pickle=False) as data:
        old = {k:data[k] for k in data.files}
    if any(v.shape != (len(y), 3) or not np.isfinite(v).all() for v in old.values()):
        raise ValueError("Invalid original comparisons")
    return roles, trained, uid, old, y, group


SOURCES = (
    "decision_scale", "decision_earth", "decision_verify", "decision_controls",
    "decision_risk", "decision_store", "distance_evaluation", "distance_score",
    "distance_fit", "mean_stack", "mean_inputs", "mean_intervals",
    "tree_reference", "fresh_score", "fresh_split", "fresh_fit",
    "landmark", "hull_replay", "replay", "metrics",
    "projection", "screen", "local_fit", "mean_evaluation",
    "frontier", "event_matches", "training_panel", "tree_comparison",
    "replay_identity", "decision_models", "decision_evaluate", "decision_metrics",
    "decision_scale_eval",
)


def posterior(tag, k, scale, records):
    """Authenticate the fitted densities as well as the configuration of their run."""
    if file_id(LEDGER) != LEDGER_SHA:
        raise ValueError("Changed source ledger")
    expected = dv.read(LEDGER)[f"{scale}_{tag}_{k}"]
    actual = {}
    for row in records:
        h, seed = row["head"], str(row["seed"])
        part = actual.setdefault(h, dict(outputs=row["outputs"], seeds={}))
        if (row["fold"] != k or row["ensemble"] != h or seed in part["seeds"]
                or row["outputs"] != part["outputs"]):
            raise ValueError("Inconsistent source models")
        part["seeds"][seed] = row["sha256"]
    if actual != expected:
        raise ValueError("Changed checkpoint or posterior")
    return {h:v["outputs"] for h, v in actual.items()}


def load_heads(trained, uid, role, tag, pilot=False):
    scale = "pilot" if pilot else "full"
    k = role.testfold
    raw, records = fresh_score.masses(trained/f"fold{k}", uid, fresh_split.BUDGETS[scale], role, False)
    return raw, posterior(tag, k, scale, records)


def identity(tag, role, sec, uid, heads, pilot=False):
    meta = earth.identity(tag, role, sec, uid)
    meta.update(stage="pilot_check" if pilot else STAGE,
                posteriors=heads, ledger=LEDGER_SHA,
                grid=(PILOT if pilot else FULL[tag])[2],
                code={name:file_id(Path(__file__).with_name(name+".py")) for name in SOURCES})
    return meta


def design(raw, j, x, role, fit_y, cal_y, groups, threshold):
    """P266, P268 and the original 50 derived predictors. No evaluation labels."""
    n = len(cal_y)
    f = mi.summarize(raw, j, threshold, n+len(role.test))
    points = {k:f[:, mi.FIELDS.index(k+"_median")].astype(float) for k in ("pool", "mix")}
    for k in tr.MODELS:
        model = tr.fit(x[role.train], fit_y, k)
        points[k] = np.r_[tr.predict(model, x, role.panel), tr.predict(model, x, role.test)]
    tilted = earth.tilts(raw, j, threshold, points["mix"], points["pool"])
    tab = {**points, **tilted}
    cal = {k:v[:n] for k, v in tab.items()}
    test = {k:v[n:] for k, v in tab.items()}
    train, held = mi.design(f[:n], cal), mi.design(f[n:], test)
    panel = ctl.Panel(x[role.train], fit_y, x[role.panel], cal_y, x[role.test], role.weights,
                      groups, threshold, train, held, cal, test)
    panel.validate()
    return panel


def scored(p, seed):
    c, h = ms.controls(p.train, p.held, p.cal_y, p.w, p.group, p.t)
    c, h = {**{k:p.cal[k] for k in mi.REPORTS}, **c}, {**{k:p.test[k] for k in mi.REPORTS}, **h}
    plans, log = ms.select(c, p.cal_y, p.t, p.w, {"P268":.5})
    out = dict(P268=plans["P268"].issue(h), anchor=h["anchor"], up16=h["up16"])
    grid = ds.Grid(p.t)
    for mode in ctl.SCORES:
        mass, fitted = ds.holdout(grid, mode, p.train, p.cal_y, p.w, p.group, seed)
        actions = []
        for start in range(0, len(p.test_x), 8192):
            batch = tuple(v[start:start+8192] for v in p.held)
            actions.append(grid.decisions(ds.predict(grid, fitted, batch)))
        valid = grid.nodes[grid.decisions(mass)]
        reports = grid.nodes[np.concatenate(actions)]
        options, rows = de.select(mode, c, valid, p.cal_y, p.t, p.w)
        name = de.name(mode)
        out[name] = de.issued(mode, options, h, reports)[name]
        log.append(rows[0])
    return out, log


def issue(panel, tag, k, j, old):
    for key in ("mix", "pool"):
        np.testing.assert_array_equal(old[key], panel.test[key])
    seed = 274000+1000*k+100*j
    scored_points, logs = scored(panel, seed)
    trees, decisions = ctl.trees(panel)
    points = {k:panel.test[k] for k in mi.REPORTS}
    points.update({k:old[v] for k, v in ORIGINAL.items()})
    if tag == "geofon":
        points["free15"] = old["free15"]
    points.update({**scored_points, **trees})
    if set(points) != set(methods(tag)):
        raise ArithmeticError("Missing scaled controls")
    return points, dict(seed=seed, risk=decisions, selection=logs,
                        features=digest_array(panel.train[1]), held=digest_array(panel.held[1]))


def compare_pilot(tag, key, rows, points, replay):
    """Raw fits on GEOFON use identical training roles at both scales."""
    wanted = set(points).difference(("eqdgr", "free15")) if replay else set(RAW)
    prior = dict(dv.predictions(earth.STAGE, key, rows, wanted))
    if tag != "geofon" or set(prior) != wanted:
        raise ValueError("Missing earlier comparison")
    errors = {}
    for name in sorted(wanted):
        diff = np.max(np.abs(prior[name]-points[name]))
        if not diff <= 1.e-9:
            raise ArithmeticError(f"Different {name} replay on {key}: {diff}")
        errors[name] = diff
    return errors


def check_plans(info, uid):
    expected_seed = 274000+1000*uid["fold"]+100*DURATIONS.index(uid["seconds"])
    if (info["seed"] != expected_seed
            or not all(re.fullmatch("[0-9a-f]{64}", info[k]) for k in ("features", "held"))):
        raise ValueError("Changed fitting seed or incomplete model inputs")
    modes = [None, *ctl.SCORES]
    prices = set(de.ev.PRICES)
    n = info["selection"][0]["high_n"]
    for mode, row in zip(modes, info["selection"], strict=True):
        allowed = set(de.ev.POINTS) | (prices if mode else set())
        a, b, beta = row["first"], row["second"], row["beta"]
        if (row["method"] != (de.name(mode) if mode else "P268") or row.get("mode") != mode
                or a not in allowed or b not in allowed or not 0. <= beta <= 1.
                or row["share"] != .5 or row["high_n"] != n or n < 0):
            raise ValueError("Different calibration choice")
        if mode and row["price_share"] != (1.-beta)*(a in prices)+beta*(b in prices):
            raise ValueError("Distribution share inconsistent with plan")
    for method, choice in zip(ctl.risk.RULES, info["risk"], strict=True):
        if (choice["method"] != method or choice["selected"] not in ctl.risk.MENU
                or choice["cal_high"] != n or not 0 <= choice["screen_high"] <= n
                or not 0 <= choice["accepted"] <= ctl.risk.BASE
                or (choice["missing_high"] and choice["selected"] != "pool")):
            raise ValueError("Different risk choices")


def save(key, uid, rows, out, info):
    path, meta = store.locations(STAGE, key)
    check_plans(info, uid)
    points = {name:np.asarray(v, float) for name, v in out.items()}
    if meta.exists() or any(v.shape != rows.shape or not np.isfinite(v).all() for v in points.values()):
        raise ValueError("Existing or invalid scale comparison")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as file:
        np.savez_compressed(file, **points)
    tmp.replace(path)
    record = dict(key=key, stage=STAGE, count=len(rows), rows=digest_array(rows),
                  identity=uid, sha256=file_id(path), **info,
                  forecast_id={k:digest_array(v) for k, v in points.items()})
    store.write(path.with_suffix(".manifest.json"), record)
    store.write(meta, record)


def read(key, uid, rows):
    path, meta = store.locations(STAGE, key)
    info = dv.read(meta)
    if (info["identity"] != uid or not path.is_file()
            or file_id(meta) != file_id(path.with_suffix(".manifest.json"))):
        raise ValueError("Source identities changed")
    check_plans(info, uid)
    values = dict(dv.predictions(STAGE, key, rows))
    if set(values) != set(methods(uid["task"])):
        raise ValueError("Different set of controls")
    return values


def check_pilot_log(info, expected):
    """Check all pilot plans, even when different choices could give identical outputs."""
    wanted = set(methods("geofon")).difference(("eqdgr", "free15"))
    if (info["identity"] != expected or info["key"] != "geofon_f0_s1"
            or set(info["errors"]) != wanted or info["seed"] != 274000
            or not all(0. <= e <= 1.e-9 for e in info["errors"].values())):
        raise ValueError("Require a matching pilot replay")
    path = store.DEST/"earthquake"/"geofon_f0_s1.json"
    if file_id(path) != "b8d52f6416c366a7dfa6b945c97ed38871f308493b83c93906fecdcaf81222df":
        raise ValueError("Changed pilot manifest")
    prior = dv.read(path)
    for key, value in prior["identity"].items():
        if key != "stage" and expected[key] != value:
            raise ValueError("Pilot assignment changed")
    ledger = pd.read_csv("results/mean_stack/geofon_decisions.csv", float_precision="round_trip")
    one = ledger.query('fold == 0 and seconds == 1 and method == "P268"')
    point, *plans = info["selection"]
    if len(one) != 1 or point != one.drop(columns=["catalogue", "fold", "seconds"]).iloc[0].to_dict():
        raise ArithmeticError("Pilot point decision changed")
    if (sorted(plans, key=lambda v:v["method"]) != sorted(prior["selection"], key=lambda v:v["method"])
            or info["risk"] != prior["risk"]):
        raise ArithmeticError("Different forecast or risk choices")
    features = pd.read_csv("results/distance_score/geofon_forecasts.csv")
    rows = features.query("fold == 0 and seconds == 1")
    if len(rows) != len(ds.MODES) or any(set(rows[k]) != {info[k]} for k in ("features", "held")):
        raise ValueError("Pilot model inputs changed")


def replay_ok(root):
    roles, trained, uid, _, _, _ = sources(root, "geofon", pilot=True)
    _, heads = load_heads(trained, uid, roles[0], "geofon", True)
    check_pilot_log(dv.read(PROOF), identity("geofon", roles[0], 1, uid, heads, True))


def run(root, tag, folds, pilot=False):
    if not pilot:
        replay_ok(root)
    start = monotonic()
    roles, trained, uid, original, y, group = sources(root, tag, pilot)
    for k in folds:
        role = roles[k]
        if k != role.testfold or (pilot and k != 0):
            raise ValueError("Unexpected scale assignment")
        raw, heads = load_heads(trained, uid, role, tag, pilot)
        for j, sec, x in tr.features(root/tag, len(y)):
            key = earth.label(tag, k, sec)
            details = identity(tag, role, sec, uid, heads, pilot)
            if not pilot and store.locations(STAGE, key)[1].exists():
                read(key, details, role.test)
                print(key, "verified", flush=True)
                continue
            panel = design(raw, j, x, role, y[role.train], y[role.panel],
                           group[role.panel], THRESHOLDS[tag])
            old = {name:v[role.test, j] for name, v in original.items()}
            points, logs = issue(panel, tag, k, j, old)
            if tag == "geofon":
                logs["errors"] = compare_pilot(tag, key, role.test, points, pilot)
            if pilot:
                proof = dict(identity=details, key=key, **logs)
                check_pilot_log(proof, identity(tag, role, 1, uid, heads, True))
                store.write(PROOF, proof)
                print(key, "pilot replay", max(logs["errors"].values()), flush=True)
                return
            save(key, details, role.test, points, logs)
            read(key, details, role.test)
            print(key, "full records verified", round(monotonic()-start, 2), flush=True)
            del panel, x
        del raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=TAGS)
    parser.add_argument("--pilot", action="store_true", help="Replay only GEOFON 0 at 1 s")
    parser.add_argument("--folds", type=int, choices=range(5), nargs="+", default=list(range(5)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = store.LOCAL/STAGE
    folder.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for fold in ([0] if args.pilot else args.folds):
            path = folder/f"{args.tag}_{fold}.lock"
            with path.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                run(Path(".cache"), args.tag, [fold], args.pilot)
