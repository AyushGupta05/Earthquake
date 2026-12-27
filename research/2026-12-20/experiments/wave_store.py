"""Private, content-checked study inputs, model states and fold prediction files."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from experiments import wave_features as wf
from experiments import wave_design as design
from experiments.local_fit import digest_array
from experiments.replay import DURATIONS
from experiments.replay_identity import file_id

CODE = Path(__file__).parent


def canonical(d):
    return json.dumps(d, allow_nan=False, sort_keys=True, separators=(",", ":"))


def pin(d):
    return hashlib.sha256(canonical(d).encode()).hexdigest()


def signature(extra=()):
    modules = ("wave_design", "wave_store", "wave_heads", *extra)
    return {m: file_id(CODE / (m + ".py")) for m in modules}


def write_once(path, obj):
    content = canonical(obj)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as f:
        f.write(content + "\n")


@dataclass(frozen=True)
class View:
    sec: int
    legacy: np.ndarray
    shape: np.ndarray
    binding: dict

    def features(self, ids, mode="F"):
        base = self.legacy[ids]
        if mode == "X":
            return base
        if mode == "F":
            return np.column_stack((base, self.shape[ids]))
        if mode == "Z":
            # End of the motion block is the sensor bit. No absolute amplitude.
            return np.column_stack((self.shape[ids], base[:, 53:]))
        raise ValueError("Unknown readout features")

    def amp(self, ids):
        return self.legacy[ids, 32].astype(float)


def views(data, root, out, files, times):
    p = root / data.tag
    spec = np.load(p / "spectra.npy", mmap_mode="r")
    with np.load(p / "motion.npz") as z:
        np.testing.assert_array_equal(z["seconds"], DURATIONS)
        motion = z["x"]
    with np.load(p / "meta.npz") as z:
        site = np.column_stack([z["static"], z["sta_lat"], z["sta_lon"]])
    n = len(data.y)
    if spec.shape != (n, 3, 32) or motion.shape != (n, 3, 22) or len(site) != n:
        raise ValueError("Invalid legacy data")
    for j, sec in enumerate(DURATIONS):
        if sec not in times:
            continue
        old = np.ascontiguousarray(np.column_stack((spec[:, j], motion[:, j], site)), dtype="f4")
        if not np.isfinite(old).all():
            raise ArithmeticError("Nonfinite legacy data")
        h = digest_array(old)
        meta = Path("results/decision/earthquake")
        for f in range(5):
            name = f"{data.tag}_f{f}_s{sec}.json"
            if json.loads((meta/name).read_text())["features"] != h:
                raise ValueError("Original input checksum differs")
        shape, new = wf.checked(wf.path(out, data.tag, int(sec)), (n, len(wf.NAMES)), files, wf.NAMES)
        yield View(int(sec), old, shape, dict(files=pin(files), legacy=h, shape=new))


def location(out, tag, fold, sec, lane):
    if tag not in design.SPLITS or fold not in range(5) or sec not in DURATIONS:
        raise ValueError("Unknown job")
    if not lane.replace("_", "").isalnum():
        raise ValueError("Invalid run name")
    return out / "runs" / tag / f"f{fold}_s{sec}" / lane


def states(path):
    return {p.name: file_id(p) for p in sorted(path.glob("model*")) if p.is_file()}


def load(path, expected=None, check_states=True):
    meta = json.loads((path / "record.json").read_text())
    if expected is not None and canonical(meta["identity"]) != canonical(expected):
        raise ValueError(f"Run settings changed for {path}")
    if check_states and states(path) != meta["states"]:
        raise ValueError("Missing or altered private model")
    archive = path / "arrays.npz"
    if file_id(archive) != meta["sha256"]:
        raise ValueError("Corrupted archive")
    with np.load(archive, allow_pickle=False) as z:
        if sorted(z.files) != sorted(meta["arrays"]):
            raise ValueError("Changed array names")
        arrays = {k: z[k] for k in z.files}
    for key, a in arrays.items():
        if digest_array(a) != meta["arrays"][key] or not np.isfinite(a).all():
            raise ValueError("Invalid saved values")
    return arrays, meta


def save(path, settings, arrays, details, start):
    if not arrays or any(not np.isfinite(a).all() for a in arrays.values()):
        raise ArithmeticError("Missing or nonfinite forecasts")
    tmp = path / "arrays.partial.npz"
    archive = path / "arrays.npz"
    if archive.exists() or tmp.exists() or (path / "record.json").exists():
        raise FileExistsError("Refusing to overwrite results")
    with tmp.open("xb") as f:
        np.savez(f, **arrays)
    tmp.rename(archive)
    saved = dict(identity=settings, sha256=file_id(archive), states=states(path),
                 arrays={k: digest_array(a) for k, a in arrays.items()},
                 details=details, elapsed=time.monotonic()-start)
    write_once(path / "record.json", saved)
    load(path, settings)
    return saved


def start_run(path, settings):
    if (path / "record.json").exists():
        return load(path, settings)
    # Never silently adopt an unsigned checkpoint or an interrupted job.
    path.mkdir(exist_ok=False, parents=True)
    write_once(path / "settings.json", settings)
    return None


def identity(data, fold, view, sample, lane, code):
    return dict(tag=data.tag, fold=fold, seconds=view.sec, lane=lane, budget=sample.budget,
                seed=sample.seed, threshold=float(data.threshold), features=view.binding,
                split=design.SPLITS[data.tag], hashes=sample.hashes(), source=code)
