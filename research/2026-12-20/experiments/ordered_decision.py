"""One deadline at a time. Only a free and a static response histogram enter."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from experiments.decision import CUTOFF,_check
from experiments.moment_audit import proposal,GROUPS
from experiments.ordered_audit import readout
from experiments.projection import UniformBins
from experiments.replay import DURATIONS,median


@dataclass(frozen=True)
class OrderedDecision:
    threshold: float
    step: np.ndarray
    method: str = "P8"

    def __post_init__(self):
        v = np.asarray(self.step,dtype=float)
        if (self.method not in ("P8","P10") or not np.isfinite(self.threshold)
            or self.threshold<3.95 or v.shape!=(GROUPS,)
            or not np.isfinite(v).all() or (v<0).any() or (v>1.).any()):
            raise ValueError("Invalid movement rule")
        object.__setattr__(self,"step",v.copy())
        self.step.flags.writeable = False

    def corrected(self,reference,center):
        r = np.asarray(reference,dtype=float)
        if (center.k!=101 or r.shape!=(center.n,) or not center.n or not np.isfinite(r).all()):
            raise ValueError("Expected one number per 101-bin posterior")
        d,g = proposal(center,r,self.threshold)
        a = r+d*self.step[g]
        if (((a>=3.95)!=(r>=3.95)).any() or ((a>=self.threshold)!=(r>=self.threshold)).any()
                or (a<r).any()):
            raise ArithmeticError("Point protection failed")
        return a

    def points(self,reference,prob):
        """Variant with a given reference for precision sensitivity."""
        r = np.asarray(reference,dtype=float)
        center = UniformBins(prob)
        a = self.corrected(r,center)
        return {"mix":r,"P7":readout(r,center,self.threshold),self.method:a}

    def __call__(self,mix,static):
        p = _check(dict(mix=mix,static=static),("mix","static"))
        return self.points(median(p["mix"]),p["static"])


def load_ordered(results,cat,f,sec):
    if cat not in CUTOFF or f not in range(5) or sec not in DURATIONS:
        raise ValueError("Unknown dataset, fold or deadline")
    rows = json.loads((Path(results)/f"moment_fit_{cat}_static.json").read_text())
    selected = [a for a in rows if a["fold"]==f and a["seconds"]==sec
                and a["method"]=="joint" and a["source"]=="static"]
    if len(selected)!=1:
        raise ValueError("No unique step table")
    return OrderedDecision(CUTOFF[cat],np.asarray(selected[0]["step"],float))


def load_ranked(results,cat,f,sec):
    """Use a fixed one-deadline rank rule without access to panel or test labels."""
    if cat not in CUTOFF or f not in range(5) or sec not in DURATIONS:
        raise ValueError("Unknown dataset, fold or deadline")
    rows = json.loads((Path(results)/f"rank_fit_{cat}_static.json").read_text())
    selected = [a for a in rows if a["fold"]==f and a["seconds"]==sec
                and a["catalogue"]==cat and a["source"]=="static" and a["threshold"]==CUTOFF[cat]]
    if len(selected)!=1:
        raise ValueError("No unique rank table")
    return OrderedDecision(CUTOFF[cat],np.asarray(selected[0]["step"],float),"P10")
