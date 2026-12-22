"""P256–257. Reassemble issued point forecasts with event-shared labels."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.metrics import metadata
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.replay_identity import file_id


TARGET = "P248"
SIMPLE = "P248_quarter"
REFS = ("mix", "pool", SIMPLE)
TAGS = (*THRESHOLDS, "earlier")
SCALES = ("pilot", "archive", "full", "earlier")


@dataclass(frozen=True)
class Panel:
    tag: str
    scale: str
    y: np.ndarray
    event: np.ndarray
    group: np.ndarray
    threshold: float
    points: dict

    @property
    def precision(self):
        # This is a diagnostic of held-out labels, never used for prediction.
        for k in (10, 100, 1000):
            if np.max(abs(np.rint(k*self.y)/k-self.y)) <= 2.e-6:
                return k
        return 0

    def validate(self):
        y = self.y
        if (y.ndim != 1 or not len(y) or not np.isfinite(y).all() or not (y >= self.threshold).any()
                or any(z.shape != y.shape or z.dtype.kind not in "iu" or z.min() < 0
                       for z in (self.event, self.group))
                or set(self.points) != {TARGET, *REFS}
                or any(z.shape != (len(y), len(DURATIONS)) or not np.isfinite(z).all()
                       for z in self.points.values())):
            raise ValueError("Incomplete matched forecast panel")
        _, index, inv = np.unique(self.event, return_index=True, return_inverse=True)
        for v in (y, self.group):
            np.testing.assert_array_equal(v, v[index][inv])

    def rows(self, references=REFS):
        for name in references:
            for j, sec in enumerate(DURATIONS):
                info = dict(catalogue=self.tag, scale=self.scale, seconds=sec, method=TARGET,
                            reference=name, threshold=self.threshold)
                yield info, self.points[TARGET][:, j], self.points[name][:, j]

    def verify_scores(self, data):
        for info, a, b in self.rows():
            d = abs(a-self.y)-abs(b-self.y)
            np.testing.assert_allclose([d.mean(), d[self.y >= self.threshold].mean()],
                                       data[info["reference"], info["seconds"]],
                                       atol=1.e-10, rtol=0.)


def previous(tag, scale):
    keys = [(k, s) for k in REFS for s in DURATIONS]
    if tag == "earlier":
        df = pd.read_csv("results/earlier/comparisons.csv")
        chosen = df[(df.subset == "all") & (df.threshold == 6) & (df.method == TARGET)]
        table = chosen.set_index(["reference", "seconds"], verify_integrity=True)
        return {k:table.loc[k, ["all_average", "high_average"]].to_numpy(float) for k in keys}
    root = Path("results/grid_projection")/scale
    df = pd.read_csv(root/(tag+"_controls.csv"))
    controls = df[df.method == TARGET].set_index(["reference", "seconds"], verify_integrity=True)
    df = pd.read_csv(root/(tag+"_direct.csv"))
    targets = df[(df.method == TARGET) & (df.reference == SIMPLE)]
    direct = targets.set_index(["seconds", "endpoint"], verify_integrity=True)
    return {(k, d):(controls.loc[(k, d), ["d_MAE", "d_tail"]].to_numpy(float)
                    if k != SIMPLE else [direct.loc[(d, e), "delta"] for e in ("all", "high")])
            for k, d in keys}


def read(path):
    return json.loads(Path(path).read_text())


def read_panel(tag, scale, root=Path(".cache")):
    if tag not in TAGS or scale not in SCALES or (tag == "earlier") != (scale == "earlier"):
        raise ValueError("Unrecognized or mismatched recording panel")
    if tag == "earlier":
        issued = root/tag/"issued.npz"
        meta = root/tag/"data/meta.npz"
        pin = read("results/earlier/evaluation.json")
        roster = Path("results/earlier/inputs.json")
        if (file_id(issued) != pin["estimates"] or file_id(roster) != pin["cohort"]
                or file_id(meta) != read(roster)["inputs"]["meta.npz"]):
            raise ValueError("Mismatched earlier estimates")
        with np.load(meta) as z:
            y, event, group = z["mag"].astype(float), z["event"], z["cluster"]
        with np.load(issued) as z:
            points = {k:z[k].astype(float) for k in (TARGET, *REFS)}
        t = 6.
    else:
        pin = read("results/fresh/inputs.json")[tag+"/meta.npz"]
        if file_id(root/tag/"meta.npz") != pin["sha256"]:
            raise ValueError("Mismatched evaluation metadata")
        y, _, event, group = metadata(root/tag, tag)
        t = THRESHOLDS[tag]
        path = root/"grid_projection"/scale/tag
        with np.load(path/"predictions.npz") as z:
            points = {k:z[k].astype(float) for k in (TARGET, SIMPLE)}
        if scale == "archive":
            with np.load(root/tag/"compact_prefix.npz") as z:
                points["mix"] = z["mix"].astype(float)
            points["pool"] = median(np.load(root/tag/"check_pool_prefix.npy",
                                             mmap_mode="r")).astype(float)
        else:
            with np.load(root/"fresh"/scale/tag/"forecasts_matched.npz") as z:
                points.update({k:z[k].astype(float) for k in ("mix", "pool")})
    panel = Panel(tag, scale, y, event, group, t, points)
    panel.validate()
    panel.verify_scores(previous(tag, scale))
    return panel
