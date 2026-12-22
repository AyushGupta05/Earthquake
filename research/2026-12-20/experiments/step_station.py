"""P270. Apply the single fitted step to the trusted P251 single-station rule."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from experiments.grid_model import GridStation
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id


RULES = ("P264_direct", "nominal")
START = "P248_quarter"
PROPOSAL = "P248_plain"


@dataclass(frozen=True)
class Steps:
    values: dict

    def __post_init__(self):
        if (set(self.values) != set(DURATIONS)
                or any(type(d) is not int or set(row) != set(RULES) for d, row in self.values.items())
                or any(type(a) not in (int, float) or not 0. <= a <= 1.
                       for row in self.values.values() for a in row.values())):
            raise ValueError("Missing or invalid step coefficient")

    def apply(self, points, seconds):
        """The scalar deployment and the vectorized research audit share this operation."""
        if type(seconds) is not int or seconds not in DURATIONS:
            raise ValueError("Unknown deadline")
        b, h = (np.asarray(points[k], dtype=float) for k in (START, PROPOSAL))
        if b.shape != h.shape or not b.size or not np.isfinite([b, h]).all():
            raise ValueError("Missing or unpaired decision endpoints")
        return {name:b+alpha*(h-b) for name, alpha in self.values[seconds].items()}

    def encode(self, tag, scale, fold, run, source):
        return dict(version=270, tag=tag, scale=scale, fold=fold, run=run, source=source,
                    values={str(d):self.values[d] for d in DURATIONS})

    @classmethod
    def decode(cls, header, tag, scale, fold, run, source):
        if (tag not in THRESHOLDS or scale not in ("pilot", "full") or type(fold) is not int
                or fold not in range(5) or header["version"] != 270 or header["tag"] != tag
                or header["scale"] != scale or header["fold"] != fold or header["run"] != run
                or header["source"] != source or set(header["values"]) != set(map(str, DURATIONS))):
            raise ValueError("Different source, rule or fold")
        return cls({d:header["values"][str(d)] for d in DURATIONS})


class StepStation:
    """Once loaded, only a single prefix, conversion factors, station and deadline are needed."""

    def __init__(self, study, folder, rule, steps, tag, scale, fold, run):
        self.steps = Steps.decode(json.loads(Path(steps).read_text()), tag, scale, fold,
                                  run, file_id(Path(rule)))
        self.station = GridStation(study, folder, rule, tag, scale, fold, run)

    def forecast(self, wave, factors, station, seconds):
        p = self.station.forecast(wave, factors, station, seconds)
        return {**p, **{k:float(v) for k, v in self.steps.apply(p, seconds).items()}}
