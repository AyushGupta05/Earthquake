"""Authenticate all prediction dependencies, then freeze the full panel before scoring."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments import decision_verify as archive
from experiments import decision_earth, fresh_score
from experiments import wave_design as wd, wave_heads as wh, wave_features as wf
from experiments import wave_fit as fit, wave_store as ws, wave_support as support
from experiments import wave_neural as neural, wave_network as net
from experiments.local_fit import digest_array
from experiments.replay_identity import file_id

PUBLIC = support.PUBLIC
FRESH_INPUTS = "03ddd69820560c03c36f3ea80c83a0ff58886047451a078470ef2f5e098ec6ce"
EXTRA = ("raw_mae", "raw_mse", "raw_lds", "raw_fds", "raw_both", "raw_bmc",
         "ordinary", "plain", "LDS", "DenseWeight", "empirical", "bonferroni", "pareto",
         "MagNet", "AMAG", "CREIME")
OLD = (*fit.HISTORICAL, *EXTRA)
REFERENCES = ("catExpandedMAE", "mix", "pool")
INPUTS = {
    "splits": "5deb55765c5681a9209c63195de932d731189ad486c906fbafa585c7aa92f59c",
    "pairing": "f5130af9405903e3d3d369aeb7b5a107cecf035fe8b29c644d35a9fa024e92c2",
    "inputs": "ec3ab240ecf70e9b98886f8ac720e3509a39b70ccec14652715882d80e35869a"
}
LAUNCHERS = {
    "initial": "489447bcbff3ff01e45129f31ea3b63a251ca5b1b0789c4b67d4d81aaa4ac73a",
    "checked": "d9acecbf002197246ea3420c56b24c8d2d9428618b40d78a40fa4677d6e009f8"
}


def input_inventory(path=Path("results/fresh/inputs.json")):
    if file_id(path) != FRESH_INPUTS:
        raise ValueError("Changed input archive manifest")
    return json.loads(path.read_text())


def target_binding(y, threshold, fold, event, seq, good):
    return ws.pin(dict(inventory=FRESH_INPUTS, threshold=float(threshold),
                       hashes=[digest_array(a) for a in (y, fold, event, seq, good)]))


def manifest(name):
    path = PUBLIC / (name+".csv")
    if file_id(path) != INPUTS[name]:
        raise ValueError("Changed pre-score cohort tables")
    with path.open() as f:
        return list(csv.DictReader(f))


def lanes(route, sec):
    if sec not in net.TIMES:
        raise ValueError("Unknown deadline")
    if route == "A":
        yield from (f"{kind}_{budget}_{arm}" for budget in wd.BUDGETS
                    for arm in wd.ARMS for kind in ("embed", "pilot"))
        yield from ("A_"+arm for arm in fit.PRIMARY)
        if sec == 1:
            yield from ("N_fit_"+arm for arm in wd.ARMS)
        yield from ("N_"+arm for arm in wd.ARMS)
    elif route == "B":
        if sec == 1:
            yield from ("B_fit_"+mode for mode in neural.B_MODES)
        yield from ("B_"+mode for mode in neural.B_MODES)
    else:
        raise ValueError("Unknown route")


def outputs(name):
    if name.startswith("embed_"):
        return ("z",)
    if "_fit_" in name:
        return ("losses",)
    if name.startswith("N_"):
        return ("direct", "probe")
    if name.startswith("pilot_"):
        return ("pilot",)
    if name.startswith("B_"):
        return (*wh.FULL, "direct")
    return wh.PART if name == "A_center" else wh.FULL


def check_rows(name, arrays, sample):
    if set(arrays) != set(outputs(name)):
        raise ValueError("Missing predictions for "+name)
    if name.startswith("embed_"):
        expected = (len(sample.e)+len(sample.p)+len(sample.t), 4)
        if arrays["z"].shape != expected or (arrays["z"][:, 2:] < 0.).any():
            raise ValueError("Wrong representation")
    elif "_fit_" in name:
        if arrays["losses"].shape != (3 if name.startswith("B_") else 1, 8, 2):
            raise ValueError("Wrong neural training histories")
    elif any(a.shape != sample.t.shape or a.dtype != np.float64 for a in arrays.values()):
        raise ValueError("Wrong outer prediction length or precision")


def model_files(name, f, sec):
    if name.startswith("embed_"):
        return {f"model_{key}_{k}.cbm" for k in range(3) for key in ("h", "distance")}
    if "_fit_" in name:
        return {f"model_{k}.pt" for k in range(3 if name.startswith("B_") else 1)}
    if name.startswith(("N_", "pilot_")):
        return {"model_pilot.cbm"}
    names = ("repeat", "tilt") if name == "A_X" and (f or sec != 1) else outputs(name)
    return {f"model_{k}.cbm" for k in names if k != "direct"}


def historical(data, f, sec, uid):
    role = data.roles[f]
    key = f"{data.tag}_f{f}_s{sec}"
    record = archive.read(archive.PUBLIC / "earthquake" / (key+".json"))
    if record["identity"] != decision_earth.identity(data.tag, role, sec, uid):
        raise ValueError("Wrong historical label or role identity")
    preds = dict(archive.predictions("earthquake", key, role.test, set(OLD)))
    if set(preds) != set(OLD):
        raise ValueError("Missing historical forecast")
    return preds, record["sha256"]


def code_for(name, tag):
    if name.startswith(("N_", "B_")):
        return ws.signature(("wave_fit", "wave_network", "wave_neural"))
    impl = ws.signature(("wave_pairs", "wave_fit"))
    if impl["wave_fit"] != LAUNCHERS["checked"]:
        raise ValueError("Unexpected study launcher")
    return impl


class Fold:
    def __init__(self, data, f, source, route):
        self.data = data
        self.f = f
        self.route = route
        self.source = source
        self.samples = {b: wd.sample(data, f, b) for b in (wd.BUDGETS if route == "A" else ("full",))}
        self.plans = {b: wd.plan(data, s) for b, s in self.samples.items()} if route == "A" else {}
        self.nets = {}
        self.steps = None
        self.features = {}
        for s in self.samples.values():
            if ws.pin(s.hashes()) != source.splits[f, s.budget]:
                raise ValueError("Run split differs from frozen selection")

        if route == "A":
            self.check_pairs()

    def check_pairs(self):
        for budget, s in self.samples.items():
            plan = self.plans[budget]
            stages = {name: [plan[k, m] for k in range(3)]
                      for name, m in (("center", 2), ("distance", 3))}
            if budget == "full":
                stages["temporal"] = [wd.groups(self.data, s.e, 2, s.seed+30)]
            for name, groups in stages.items():
                expected = self.source.pairing[self.f, budget, name]
                actual = support.audit_plan(self.data, s, groups)
                if any(str(value) != expected[key] for key, value in actual.items()):
                    raise ValueError("Pairing differs from the frozen design")

    def expected(self, name, sec):
        budget = name.split("_")[1] if name.startswith(("embed_", "pilot_")) else "full"
        s = self.samples[budget]
        view = SimpleNamespace(sec=sec, binding=self.source.features[sec])
        ident = ws.identity(self.data, self.f, view, s, name, code_for(name, self.data.tag))
        arm = name.split("_")[-1]
        if name.startswith("embed_"):
            ident["pair_ids"] = {str(key): [digest_array(z.rows), digest_array(z.ids(arm))]
                                 for key, z in self.plans[budget].items()}
        elif name.startswith(("A_", "pilot_")):
            ident["dependency"] = None
            if arm not in ("X", "F"):
                dep = "pair" if arm == "center" else arm
                ident["dependency"] = self.features[sec, budget, dep]
        elif "_fit_" in name:
            ident.update(inputs=self.source.joint, torch=str(torch.__version__))
        else:
            ident["fit"] = self.nets[arm]
        return ident, s

    def check_training(self, name, s, record, values):
        arm = name.split("_")[-1]
        log = record["details"]
        losses = []
        for k, t in enumerate(log["trace"]):
            tr = s.e if self.route == "A" else s.e[s.block != k]
            if (t["seed"] != s.seed+(60 if self.route == "A" else 70+k)
                    or t["rows"] != digest_array(tr) or len(t["updates"]) != 8
                    or min(t["updates"]) <= 0):
                raise ValueError("Wrong neural training panel")
            if self.steps is None:
                self.steps = {}
            if self.steps.setdefault(k, t["updates"]) != t["updates"]:
                raise ValueError("Unequal neural budgets")
            losses.append(t["losses"])
        np.testing.assert_array_equal(losses, values["losses"])
        if self.route == "A":
            g = wd.groups(self.data, s.e, 2, s.seed+30)
            if (digest_array(g.ids(arm)) != log["paired"]
                    or g.audit(self.data.event) != log["groups"]):
                raise ValueError("Wrong neural pairing")
        self.nets[arm] = ws.pin(record)

    def validate(self, out, name, sec):
        path = ws.location(out, self.data.tag, self.f, sec, name)
        ident, s = self.expected(name, sec)
        saved = json.loads((path / "settings.json").read_text())
        early = name.startswith(("embed_", "pilot_")) or (
            self.data.tag == "geofon" and name in ("A_X", "A_F"))
        if early and saved["source"]["wave_fit"] == LAUNCHERS["initial"]:
            ident["source"]["wave_fit"] = LAUNCHERS["initial"]
        if ws.canonical(saved) != ws.canonical(ident):
            raise ValueError(f"Unmatched training identity at {path}")
        values, record = ws.load(path, ident)
        check_rows(name, values, s)
        if set(record["states"]) != model_files(name, self.f, sec):
            raise ValueError(f"Missing saved state or unsupported fit at {path}")
        if "_fit_" in name:
            self.check_training(name, s, record, values)
        elif name.startswith("embed_"):
            self.features[sec, s.budget, name.split("_")[-1]] = record["sha256"]
        else:
            info = record["details"]
            ids = s.p if name.startswith("N_") else s.train
            if info["n"] != len(ids) or info["high"] != int((self.data.y[ids] >= self.data.threshold).sum()):
                raise ValueError("Mismatched training count")
        return values, record



def cohort(data, root):
    expected = input_inventory()
    for name in ("meta.npz", "overlap.npz", "shared_origins.npz"):
        if file_id(root/data.tag/name) != expected[data.tag+"/"+name]["sha256"]:
            raise ValueError("Changed raw scoring inputs")
    targets = target_binding(data.y, data.threshold, data.fold, data.event, data.seq, data.good)
    inputs = {int(i["seconds"]): i for i in manifest("inputs") if i["tag"] == data.tag}
    inputs_by_time = {t: {k: row[k] for k in ("files", "legacy", "shape")} for t, row in inputs.items()}
    all_inputs = [dict(**inputs_by_time[t], tokens=inputs[t]["tokens"]) for t in net.TIMES]
    seqs = {(int(r["fold"]), r["budget"]): r["split"] for r in manifest("splits")
            if r["tag"] == data.tag}
    uid = fresh_score.check(root/"fresh"/"pilot"/data.tag, data.tag, "pilot", data.roles, root/data.tag)
    grouping = {(int(r["fold"]), r["budget"], r["stage"]): r for r in manifest("pairing")
                if r["tag"] == data.tag}
    if len(grouping) != 45 or len(seqs) != 20:
        raise ValueError("Inconsistent training design")
    return SimpleNamespace(features=inputs_by_time, joint=all_inputs, splits=seqs, uid=uid,
                           pairing=grouping, targets=targets,
                           archives={s: row["historic"] for s, row in inputs.items()})


def fold_record(data, root, out, route, f, source):
    fold = Fold(data, f, source, route)
    result = []
    for sec in net.TIMES:
        earlier, h = historical(data, f, sec, source.uid)
        records, tags = {}, {}
        for name in lanes(route, sec):
            values, meta = fold.validate(out, name, sec)
            if name == "A_X":
                for obj in ("mae", "rmse"):
                    np.testing.assert_array_equal(values[obj], earlier["catExpanded"+obj.upper()])
            records[name] = ws.pin(meta)
            tags[name] = len(meta["states"])
        result.append(dict(tag=data.tag, fold=f, seconds=sec, route=route, n=len(data.roles[f].test),
                           runs=len(records), states=sum(tags.values()), archive=h,
                           targets=source.targets, signed=ws.pin(records)))
    return result


def seal(root, out, route, public):
    if json.loads((PUBLIC/"launchers.json").read_text()) != LAUNCHERS:
        raise ValueError("Unrecognized implementation versions")
    rows = []
    for tag in wd.SPLITS:
        data = wd.dataset(root, tag)
        source = cohort(data, root)
        by_sec = {s: [] for s in net.TIMES}
        for f in range(5):
            checks = fold_record(data, root, out, route, f, source)
            for r in checks:
                by_sec[r["seconds"]].append(r["archive"])
            rows.extend(checks)
            print(tag, f, "verified", flush=True)
        if any(ws.pin(keys) != source.archives[sec] for sec, keys in by_sec.items()):
            raise ValueError("Historical forecast archive changed")
    if len(rows) != 75:
        raise ArithmeticError("Missing case")
    support.write_table(public, "seal_"+route.lower(), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=["A", "B"])
    parser.add_argument("--root", default=wf.ROOT, type=Path)
    parser.add_argument("--out", default=wf.OUT, type=Path)
    parser.add_argument("--public", default=PUBLIC, type=Path)
    args = parser.parse_args()
    seal(args.root, args.out, args.route, args.public)


if __name__ == "__main__":
    main()
