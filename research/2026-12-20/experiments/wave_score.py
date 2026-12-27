"""Score only a complete, pre-sealed waveform route in original recording order."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np

from experiments import decision_verify as history, fresh_split
from experiments import wave_design as wd, wave_features as wf, wave_seal as seal
from experiments import wave_heads as heads, wave_network as net
from experiments import wave_inference, wave_store as ws, wave_support as support
from experiments import wave_verify
from experiments.replay_identity import file_id

MAIN = {"A": "A_pair_D", "B": "B_positive_D"}
TESTS = {
    "D": ("A_pair_D", "A_ordinary_D", "A_shuffled_D"),
    "mae": ("A_pair_mae", "A_ordinary_mae", "A_shuffled_mae"),
    "direct": ("N_pair_direct", "N_ordinary_direct", "N_shuffled_direct"),
    "probe": ("N_pair_probe", "N_ordinary_probe", "N_shuffled_probe")
}


def references(route):
    return (("A_F_D", "A_shuffled_D", "A_ordinary_D") if route == "A"
            else ("A_F_D", "B_signed_D"))


def matched(route):
    return tuple(MAIN[route][:-1]+suffix for suffix in ("mae", "rmse", "C"))


def scarcity_pair(budget, control):
    return (f"pilot_{budget}_pair", f"pilot_{budget}_{control}")


def comparisons(route):
    """No selection by score, sign or support."""
    main = MAIN[route]
    pairs, shifts = [], []

    def versus(name, *refs):
        for ref in refs:
            if name != ref and (name, ref) not in pairs:
                pairs.append((name, ref))

    versus(main, *seal.OLD, *matched(route), *references(route), "A_X_D", "A_F_mae", "A_F_rmse")
    if route == "A":
        versus(main, "A_center_D", "A_ordinary_mae", "A_shuffled_mae", "N_ordinary_probe")
        for name, left, right in TESTS.values():
            versus(name, left, right, *seal.REFERENCES)
        for k in ("C", "rmse", "tilt"):
            versus("A_pair_"+k, "A_ordinary_"+k, "A_shuffled_"+k, "catExpandedMAE")
        for k in ("A_F_D", "A_F_mae", "A_X_D", "A_center_D", "A_ordinary_D", "A_shuffled_D"):
            versus(k, *seal.REFERENCES)
        versus("A_F_D", "A_X_D")
        for control in ("ordinary", "shuffled"):
            for budget in wd.BUDGETS:
                versus(*scarcity_pair(budget, control))
            for thin, full in (("half", "full"), ("quarter", "half"), ("quarter", "full"),
                               ("records", "full"), ("quarter", "records")):
                shifts.append((*scarcity_pair(thin, control), *scarcity_pair(full, control)))
    else:
        versus(main, "A_pair_D", "B_positive_direct", "B_signed_mae", "B_signed_C")
        for k in ("D", "C", "mae", "rmse", "tilt", "direct"):
            versus("B_positive_"+k, "B_signed_"+k, *seal.REFERENCES)
        versus("B_signed_D", *seal.REFERENCES)
    return pairs, shifts


def locks(public, route, expected):
    p = public / f"seal_{route.lower()}.csv"
    if not expected or file_id(p) != expected:
        raise ValueError("Supply the exact forecast seal digest recorded before scoring")
    with p.open() as f:
        table = list(csv.DictReader(f))
    keys = {(q["tag"], int(q["fold"]), int(q["seconds"])): q for q in table}
    required = {(t, k, d) for t in wd.SPLITS for k in range(5) for d in net.TIMES}
    if (len(table) != 75 or set(keys) != required
            or any(q["route"] != route for q in table)):
        raise ValueError("Incomplete or repeated panel")
    return keys


def unpack(path, rows, name):
    """Read the prediction archive independently of the training loader."""
    meta = json.loads((path / "record.json").read_text())
    identity = meta["identity"]
    if identity["lane"] != name or identity["hashes"][3] != history.pin(rows):
        raise ValueError("Mismatched output rows")
    if "_fit_" in name or name.startswith("embed_"):
        return {}, meta
    src = path / "arrays.npz"
    if history.digest(src) != meta["sha256"]:
        raise ValueError("Changed forecast file")
    with np.load(src, allow_pickle=False) as z:
        if (set(z.files) != set(seal.outputs(name)) or set(z.files) != set(meta["arrays"])
                or len(set(z.files)) != len(z.files)):
            raise ValueError("Missing or repeated forecast")
        points = {k: z[k] for k in z.files}
    for k, v in points.items():
        if (v.shape != rows.shape or v.dtype != np.float64 or not np.isfinite(v).all()
                or history.pin(v) != meta["arrays"][k]):
            raise ArithmeticError("Altered estimate")
    # Compute the equal-weight means a second way as well.
    pp = heads.with_means(points)
    for key, third in (("C", "repeat"), ("D", "tilt")):
        if key in pp:
            raw = np.stack([points["mae"], points["rmse"], points[third]])
            np.testing.assert_array_equal(pp[key], raw.mean(axis=0))
    pred = {name if k == "pilot" else f"{name}_{k}": v for k, v in pp.items()}
    return pred, meta


def one_fold(out, tag, f, sec, rows, route, lock):
    if int(lock["n"]) != len(rows):
        raise ValueError("Different test denominator")
    points, fingerprint = {}, {}
    for name in seal.lanes(route, sec):
        path = ws.location(out, tag, f, sec, name)
        pred, meta = unpack(path, rows, name)
        ident = meta["identity"]
        if ((ident["tag"], ident["fold"], ident["seconds"]) != (tag, f, sec)
                or set(pred).intersection(points)):
            raise ValueError("Wrong fold or duplicate names")
        fingerprint[name] = ws.pin(meta)
        points.update(pred)
    if len(fingerprint) != int(lock["runs"]) or ws.pin(fingerprint) != lock["signed"]:
        raise ValueError("Unsealed or changed prediction dependencies")
    return points


def panel(out, route, tag, fold, sec, digests):
    result = {}
    seen = np.zeros(len(fold), dtype=np.int8)
    for f in range(5):
        rows = np.flatnonzero(fold == f)
        seen[rows] += 1
        key = f"{tag}_f{f}_s{sec}"
        frozen = history.read(history.PUBLIC/"earthquake"/(key+".json"))
        point = dict(history.predictions("earthquake", key, rows, set(seal.OLD)))
        if set(point) != set(seal.OLD):
            raise ValueError("Missing baseline")
        for stage in (("A",) if route == "A" else ("A", "B")):
            lock = digests[stage][tag, f, sec]
            if frozen["sha256"] != lock["archive"]:
                raise ValueError("Changed historical comparison")
            new = one_fold(out, tag, f, sec, rows, stage, lock)
            if stage == "A" and route == "B":
                new = {k: v for k, v in new.items()
                       if k in ("A_X_D", "A_F_D", "A_F_mae", "A_F_rmse", "A_pair_D")}
            point.update(new)
        if not result:
            result = {name: np.empty(len(fold), float) for name in point}
        if not len(rows) or point.keys() != result.keys():
            raise ValueError("Missing fold or inconsistent panel")
        for key, values in point.items():
            result[key][rows] = values
    np.testing.assert_array_equal(seen, 1)
    return result


def raw(root, tag):
    """Original labels and identifiers. No joins to predictions by position alone."""
    expected = seal.input_inventory()
    for name in ("meta.npz", "overlap.npz", "shared_origins.npz"):
        p = root / tag / name
        if file_id(p) != expected[tag+"/"+name]["sha256"]:
            raise ArithmeticError("Changed labels, splits or exclusions")
    with np.load(root / tag / "meta.npz", allow_pickle=False) as z:
        y, fold, event, seq = (z[k] for k in ("mag", "fold", "event", "cluster"))
    good = fresh_split.clean(root, tag, fold)
    return y.astype(float), history.EARTH[tag], fold, event, seq, good


def evaluate_case(data, predictions, route, tag):
    pairs, shifts = comparisons(route)
    y, threshold, fold, event, seq, good = data
    result = wave_inference.evaluate(y, threshold, fold, event, seq, good, predictions, pairs,
                                     seed=28310+list(wd.SPLITS).index(tag), draws=2000, scarcity=shifts)
    proof = wave_verify.verify(y, threshold, fold, predictions, result, expected_pairs=pairs,
                               expected_scarcity=shifts)
    result["checks"] = [proof]
    return result


def score_tag(root, out, public, route, tag, digests):
    data = raw(root, tag)
    target = seal.target_binding(*data)
    for table in digests.values():
        if any(table[tag, f, sec]["targets"] != target for f in range(5) for sec in net.TIMES):
            raise ValueError("Labels, folds, event identities or clean masks differ from seal")
    rows = defaultdict(list)
    start = monotonic()
    for sec in net.TIMES:
        points = panel(out, route, tag, data[2], sec, digests)
        result = evaluate_case(data, points, route, tag)
        del points
        for key, table in result.items():
            rows[key].extend(dict(tag=tag, seconds=sec, **x) for x in table)
        print("Verified", route, tag, sec, round(monotonic()-start, 2), flush=True)
    for key, table in rows.items():
        if table:
            support.write_table(public, f"{route.lower()}_{tag}_{key}", table)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=tuple(MAIN))
    p.add_argument("--seal-a", required=True)
    p.add_argument("--seal-b")
    p.add_argument("--root", type=Path, default=wf.ROOT)
    p.add_argument("--out", type=Path, default=wf.OUT)
    p.add_argument("--public", type=Path, default=support.PUBLIC)
    p.add_argument("--tags", nargs="+", choices=tuple(wd.SPLITS), default=list(wd.SPLITS))
    args = p.parse_args()
    proofs = {"A": locks(args.public, "A", args.seal_a)}
    if args.route == "B":
        proofs["B"] = locks(args.public, "B", args.seal_b)
    for tag in args.tags:
        score_tag(args.root, args.out, args.public, args.route, tag, proofs)


if __name__ == "__main__":
    main()
