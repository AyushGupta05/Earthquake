"""Local individual predictions and public aggregate identities. No evaluation targets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import decision_controls as controls, decision_data as data
from experiments.local_fit import digest_array
from experiments.replay_identity import file_id


DEST = Path("results/decision")
LOCAL = Path(".cache/decision/forecasts")
MODES = (*data.STAGES, "earthquake")
WAVE = ("MagNet", "AMAG", "CREIME")


def names(stage):
    if stage not in MODES:
        raise ValueError("Unrecognized study")
    return (*controls.POINTS, *controls.NAMES, *(WAVE if stage == "earthquake" else ("leafMedian",)))


def clean(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unexpected log entry {type(value)}")


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=2, default=clean, allow_nan=False)+"\n")
    tmp.replace(path)


def locations(stage, key, root=LOCAL, dest=DEST):
    return root/stage/(key+".npz"), dest/stage/(key+".json")


def record(stage, key, rows, points, identity, info, root=LOCAL, dest=DEST):
    private, public = locations(stage, key, root, dest)
    if (rows.ndim != 1 or not len(rows) or np.unique(rows).size != len(rows)
            or set(points) != set(names(stage)) or public.exists()):
        raise ValueError("Existing record, incomplete methods or duplicate rows")
    output = {k:np.asarray(points[k], float) for k in names(stage)}
    if any(v.shape != rows.shape or not np.isfinite(v).all() for v in output.values()):
        raise ValueError("Invalid forecast array")
    for k in controls.NET_NAMES:
        verify = np.mean([output[k+"_"+str(s)] for s in controls.mlp.SEEDS], axis=0)
        np.testing.assert_array_equal(output[k], verify)
    private.parent.mkdir(parents=True, exist_ok=True)
    tmp = private.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **output)
    tmp.replace(private)
    meta = dict(key=key, stage=stage, count=len(rows), rows=digest_array(rows), identity=identity,
                forecast_id={k:digest_array(v) for k, v in output.items()},
                sha256=file_id(private), **info)
    write(public, meta)
    return manifest(stage, key, rows, identity, root, dest)


def manifest(stage, key, rows=None, identity=None, root=LOCAL, dest=DEST):
    private, public = locations(stage, key, root, dest)
    meta = json.loads(public.read_text())
    if (meta["key"] != key or meta["stage"] != stage or meta["sha256"] != file_id(private)
            or set(meta["forecast_id"]) != set(names(stage)) or meta["count"] < 1
            or (identity is not None and identity != meta["identity"])
            or (rows is not None and (meta["rows"] != digest_array(rows)
                                      or meta["count"] != len(rows)))):
        raise ValueError("Forecast, role or study mismatch")
    return meta


def read(stage, key, rows, identity, root=LOCAL, dest=DEST, requested=None):
    meta = manifest(stage, key, rows, identity, root, dest)
    with np.load(locations(stage, key, root, dest)[0], allow_pickle=False) as a:
        if set(a.files) != set(names(stage)):
            raise ValueError("Incomplete forecast file")
        forecasts = {k:a[k] for k in (names(stage) if requested is None else requested)}
    for k, v in forecasts.items():
        if (v.shape != rows.shape or not np.isfinite(v).all()
                or digest_array(v) != meta["forecast_id"][k]):
            raise ValueError("Forecast hash mismatch")
    return forecasts


def seal(stage, root=LOCAL, dest=DEST, create=False):
    """Only a complete chronological stage can unlock the shuffled diagnostic."""
    if stage not in data.STAGES:
        raise ValueError("No seal for this stage")
    mapping = {}
    if stage == "shuffle":
        seal("time", root, dest)
        mapping["prior"] = file_id(dest/"time"/"seal.json")
    for k in data.SOURCES:
        info = manifest(stage, k, root=root, dest=dest)
        if (info["identity"]["task"] != k or info["identity"]["stage"] != stage
                or info["identity"]["archive"] != data.SOURCES[k][1]):
            raise ValueError("Unmatched source")
        mapping[k] = file_id(locations(stage, k, root, dest)[1])
    path = dest/stage/"seal.json"
    if create and not path.is_file():
        write(path, mapping)
    if json.loads(path.read_text()) != mapping:
        raise ArithmeticError("Study changed after sealing")
    return mapping
