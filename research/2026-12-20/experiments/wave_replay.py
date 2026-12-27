"""Cold inference from every new state. No test errors are computed here."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import catboost as cb
import numpy as np
import torch

from experiments import wave_design as wd, wave_features as wf, wave_heads as wh
from experiments import wave_network as net, wave_neural as jobs, wave_pairs as wp
from experiments import wave_seal as seal, wave_store as ws, wave_support as support
from experiments.local_fit import digest_array
from experiments.replay_identity import file_id

STAGES = {"A": ("scarcity", "primary", "network"), "B": ("fallback",)}


def stage_for(name):
    if name.startswith(("pilot_", "embed_")):
        return "scarcity"
    return {"A": "primary", "N": "network", "B": "fallback"}[name.split("_")[0]]


def tree(path, key, loss, seed, depth, trees, rate, fixed=False):
    m = cb.CatBoost().load_model(str(path/("model_"+key+".cbm")))
    args = m.get_all_params()
    if (args["loss_function"] != loss or args["random_seed"] != seed
            or args["depth"] != depth or m.tree_count_ != trees
            or args["l2_leaf_reg"] != 3 or abs(args["learning_rate"]-rate) > 1e-7
            or (fixed and args["bootstrap_type"] != "No")):
        raise ValueError(f"Wrong fitted model at {path}/{key}")
    return m


def exact(got, ref):
    if got.shape != ref.shape or got.dtype != ref.dtype or digest_array(got) != digest_array(ref):
        raise ArithmeticError("Replayed inference differs from archived predictions")


def encoder(path, s, arm, k, v, plan, log):
    """Rebuild the shift on the assigned fitting rows, then check the held peer diagnostic."""
    h = tree(path, f"h_{k}", "RMSE" if arm == "ordinary" else "QueryRMSE",
             s.seed+40+k, 6, 240, .06, True)
    d = tree(path, f"distance_{k}", "MultiRMSE", s.seed+50+k, 6, 200, .06, True)
    group = plan[(k+1) % 3, 2]
    out = wh.predict(h, v.features(group.ids(arm), "Z"))
    center = float(np.average(out, weights=group.weight))
    if center != log["center"]:
        raise ValueError("Inconsistent amplitude center")
    obj = wp.Encoder(h, center, d, np.asarray(log["null"]))
    if ws.canonical(wp.diagnostics(v, obj, plan[k, 3])) != ws.canonical(log):
        raise ArithmeticError("Training-role diagnostic has changed")
    return obj


def embedding(v, s, models, batch=16384):
    if len(models) != 3 or set(np.unique(s.block)) != {0, 1, 2}:
        raise ValueError("Missing inner role")
    ids = np.r_[s.e, s.p, s.t]
    got = np.empty((len(ids), 4), dtype=np.float32)
    for i in range(0, len(ids), batch):
        rows = ids[i:i+batch]
        z = v.features(rows, "Z")
        a = v.amp(rows)
        temp = []
        for enc in models:
            h = wh.predict(enc.amplitude, z)-enc.center
            d = wh.predict(enc.distances, z).clip(min=0.)
            temp.append(np.column_stack((h, a-h, d)))
        stacked = np.stack(temp, axis=0)
        result = stacked.mean(axis=0)
        block = s.block[i:i+len(rows)]
        result[:len(block)] = stacked[block, np.arange(len(block))]
        got[i:i+len(rows)] = result
    return got


def neural_features(models, source, s, j, route):
    hold = np.r_[s.p, s.t]
    if route == "A":
        if len(models) != 1:
            raise ValueError("Expected one fitted temporal network")
        return models[0].predict(source, hold, j)
    if route != "B" or len(models) != 3 or set(np.unique(s.block)) != {0, 1, 2}:
        raise ValueError("Wrong temporal cross-fit")
    z = np.empty((len(s.e)+len(hold), 4), dtype=np.float32)
    held = []
    for k, m in enumerate(models):
        pos = np.flatnonzero(s.block == k)
        z[pos] = m.predict(source, s.e[pos], j)
        held.append(m.predict(source, hold, j))
    z[len(s.e):] = np.mean(held, axis=0, dtype=np.float64)
    return z


def replay_heads(path, v, ids, lane, extra, arrays, record):
    trees = {}
    for name in record["states"]:
        key = name.removeprefix("model_").removesuffix(".cbm")
        spec = (6, 192, .08) if key == "pilot" else (8, 512, .05)
        m = tree(path, key, "RMSE" if key == "rmse" else "MAE",
                 4202 if key in ("tilt", "repeat") else 4201, *spec)
        trees["probe" if lane.startswith("N_") else key] = m
    if not trees:
        raise ValueError("Missing readout")
    if extra is not None and len(extra) != len(ids):
        raise ValueError("Invalid test representation")
    for i in range(0, len(ids), 8192):
        rows = ids[i:i+8192]
        x = v.features(rows, "X" if lane == "A_X" else "F")
        if extra is not None:
            x = np.column_stack((x, extra[i:i+len(rows)]))
        if x.shape[1] != record["details"]["width"]:
            raise ValueError("Wrong feature width")
        for key, m in trees.items():
            exact(wh.predict(m, x), arrays[key][i:i+len(rows)])
    return len(ids)*len(trees)


def load_neural(out, data, f, kind, arm):
    lane = kind+"_fit_"+arm
    path = ws.location(out, data.tag, f, 1, lane)
    _, fit = ws.load(path)
    states = sorted(seal.model_files(lane, f, 1))
    if sorted(fit["states"]) != states:
        raise ValueError("Missing network state")
    models = [net.Trained.restore(path/p) for p in states]
    if any(m.net.mode != ("paired_loss" if kind == "N" else arm) for m in models):
        raise ValueError("Wrong fitted network mode")
    return models, ws.pin(fit)


def cold(out, data, f, v, source, stage, samples, plans, models):
    """Replay even the in-fold features with recorded out-of-part assignments."""
    route = "B" if stage == "fallback" else "A"
    pins = {}
    n_states = forecasts = features = carried = 0
    for lane in seal.lanes(route, v.sec):
        if stage_for(lane) != stage:
            continue
        path = ws.location(out, data.tag, f, v.sec, lane)
        values, record = ws.load(path)
        pins[lane] = ws.pin(record)
        n_states += len(record["states"])
        if set(record["states"]) != seal.model_files(lane, f, v.sec):
            raise ValueError("Wrong registered state files")
        budget = lane.split("_")[1] if stage == "scarcity" else "full"
        arm = lane.split("_")[-1]
        s = samples[budget]
        seal.check_rows(lane, values, s)
        ident = record["identity"]
        if (ident["hashes"] != s.hashes() or ident["features"] != v.binding or
                (ident["tag"], ident["fold"], ident["seconds"], ident["lane"]) !=
                (data.tag, f, v.sec, lane)):
            raise ValueError("Replay role mismatch")
        extra = None
        if lane.startswith("embed_"):
            encs = [encoder(path, s, arm, k, v, plans[budget], record["details"][k])
                    for k in range(3)]
            z = embedding(v, s, encs)
            exact(z, values["z"])
            features += z.size
            continue
        if "_fit_" in lane:
            models[arm] = load_neural(out, data, f, lane[0], arm)
            continue
        if lane.startswith(("N_", "B_")):
            nets, pin = models[arm]
            if ident["fit"] != pin:
                raise ValueError("Wrong parent network")
            z = neural_features(nets, source, s, net.TIMES.index(v.sec), route)
            if digest_array(z) != record["details"]["z"]:
                raise ArithmeticError("Temporal feature mismatch")
            features += z.size
            extra = z[-len(s.t):]
            exact(extra[:, int(route == "B")].astype(float), values["direct"])
            forecasts += len(s.t)
        elif arm not in ("X", "F"):
            parent = "embed_"+budget+("_pair" if arm == "center" else "_"+arm)
            matrix, meta = ws.load(ws.location(out, data.tag, f, v.sec, parent))
            if meta["sha256"] != ident["dependency"]:
                raise ValueError("Incorrect embedding parent")
            extra = matrix["z"][-len(s.t):, :2 if arm == "center" else 4]
        if lane == "A_X" and (f or v.sec != 1):
            # Historical 4201 arrays are authenticated by seal. There is no new fit here.
            carried += 2*len(s.t)
        forecasts += replay_heads(path, v, s.t, lane, extra, values, record)
    if not pins:
        raise ValueError("No replay jobs")
    return dict(tag=data.tag, fold=f, seconds=v.sec, stage=stage, route=route,
                n=len(samples["full"].t), states=n_states, features=int(features),
                forecasts=forecasts, reused=carried, pins=pins)


def run(args):
    data = wd.dataset(args.root, args.tag)
    if args.stage in ("network", "fallback"):
        views, source, _ = jobs.inputs(data, args.root, args.out, args.study)
    else:
        files = wf.sources(args.root, data.tag, args.study)
        views = tuple(ws.views(data, args.root, args.out, files, net.TIMES))
        source = None
    budgets = wd.BUDGETS if args.stage == "scarcity" else ("full",)
    for f in range(5):
        models = {}
        samples = {b: wd.sample(data, f, b) for b in budgets}
        plans = {b: wd.plan(data, s) for b, s in samples.items()} if args.stage == "scarcity" else {}
        for v in views:
            result = cold(args.out, data, f, v, source, args.stage, samples, plans, models)
            base = args.out/"replayed"/args.stage/data.tag
            path = base/f"f{f}_s{v.sec}.json"
            if path.exists():
                if json.loads(path.read_text()) != result:
                    raise ValueError("Cold replay result changed")
            else:
                ws.write_once(path, result)
            print(data.tag, f, v.sec, args.stage, result["states"], result["forecasts"], flush=True)


def stage_counts(stage, splits, n, f, sec):
    """Compute scalar coverage independently from the archived training counts."""
    if set(splits) != set(wd.BUDGETS) or n <= 0 or any(min(q) < 1 for q in splits.values()):
        raise ValueError("Incomplete replay split")
    e, p = splits["full"]
    width = {"scarcity": 3*4*sum(a+b+n for a, b in splits.values()),
             "primary": 0, "network": 3*35*(p+n),
             "fallback": 2*4*(e+p+n)}
    count = {"scarcity": 12, "primary": 23, "network": 6, "fallback": 10}
    old = (2*n if stage == "primary" and (f or sec != 1) else 0)
    route = "B" if stage == "fallback" else "A"
    num = sum(len(seal.model_files(key, f, sec)) for key in seal.lanes(route, sec) if stage_for(key) == stage)
    return dict(states=num, features=width[stage], forecasts=count[stage]*n-old, reused=old)


def combine(row, parts, splits):
    pins = {}
    total = dict(states=0, features=0, forecasts=0, reused=0)
    route, f, sec = row["route"], int(row["fold"]), int(row["seconds"])
    if sorted(x["stage"] for x in parts) != sorted(STAGES[route]):
        raise ValueError("Missing or duplicate replay stage")
    for piece in parts:
        if any(str(piece[k]) != str(row[k]) for k in ("tag", "fold", "seconds", "route", "n")):
            raise ValueError("Wrong manifest entry")
        for name, h in piece["pins"].items():
            if name in pins or stage_for(name) != piece["stage"]:
                raise ValueError("Unexpected replay identity")
            pins[name] = h
        expected_counts = stage_counts(piece["stage"], splits, int(row["n"]), f, sec)
        for key in total:
            if piece[key] != expected_counts[key]:
                raise ValueError("Changed coverage for "+piece["stage"])
            total[key] += piece[key]
    expected = set(seal.lanes(route, sec))
    n = int(row["n"])
    old = (2*n if route == "A" and (f or sec != 1) else 0)
    count = sum(len(seal.outputs(k)) for k in expected if not k.startswith("embed_") and "_fit_" not in k)
    if (expected != pins.keys() or len(pins) != int(row["runs"]) or ws.pin(pins) != row["signed"]
            or total["states"] != int(row["states"]) or total["features"] <= 0
            or total["reused"] != old or total["forecasts"] != n*count-old):
        raise ValueError("Cold replay does not match seal")
    return {k: row[k] for k in ("tag", "fold", "seconds", "route", "n", "signed")} | total


def reconcile(out, public, route, sha):
    path = public/("seal_"+route.lower()+".csv")
    if file_id(path) != sha:
        raise ValueError("Use the published pre-score digest")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keys = {(a, b, c) for a in wd.SPLITS for b in range(5) for c in net.TIMES}
    if len(rows) != len(keys) or keys != {(x["tag"], int(x["fold"]), int(x["seconds"])) for x in rows}:
        raise ValueError("Bad catalogue coverage")
    design = seal.manifest("splits")
    results = []
    for row in rows:
        if row["route"] != route:
            raise ValueError("Wrong replay route")
        name = f'f{row["fold"]}_s{row["seconds"]}.json'
        pieces = [json.loads((out/"replayed"/stage/row["tag"]/name).read_text()) for stage in STAGES[route]]
        splits = {item["budget"]: (int(item["e_rows"]), int(item["p_rows"])) for item in design
                  if (item["tag"], item["fold"]) == (row["tag"], row["fold"])}
        results.append(combine(row, pieces, splits))
    support.write_table(public, "replay_"+route.lower(), results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=wf.ROOT)
    parser.add_argument("--out", type=Path, default=wf.OUT)
    parser.add_argument("--study", type=Path, default=Path("../../tailrisk"))
    sub = parser.add_subparsers(dest="op", required=True)
    check = sub.add_parser("run")
    check.add_argument("stage", choices=sum(STAGES.values(), ()))
    check.add_argument("tag", choices=wd.SPLITS)
    merge = sub.add_parser("verify")
    merge.add_argument("route", choices=STAGES)
    merge.add_argument("sha")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.op == "run":
        run(args)
    else:
        reconcile(args.out, support.PUBLIC, args.route, args.sha)


if __name__ == "__main__":
    main()
