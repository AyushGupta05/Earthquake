"""P185 and P189. Apply the evidence responses within each calibration block."""
from dataclasses import dataclass
import numpy as np

from experiments import exchange_policy as base
from experiments import yardstick
from experiments.landmark import block_split, inner
from experiments.menu_policy import Panel
from experiments import switch_gains, resolvent_gains


@dataclass(frozen=True)
class Program:
    design: type
    methods: tuple
    alternate: str
    folder: str
    previous: tuple = ()

    @property
    def primary(self):
        return self.methods[0]

    @property
    def sources(self):
        return self.primary, self.primary+"_pool"

    def alias(self, source, key):
        if source == self.sources[1]:
            return source+{self.primary:"", "model":"_model",
                           self.alternate:self.alternate[len(self.primary):]}[key]
        return self.primary+"_model" if key == "model" else key

    @property
    def names(self):
        a, b = self.sources
        return (tuple(self.alias(a, key) for key in self.methods if key != "direct")
                +tuple(self.alias(b, key) for key in (self.primary, self.alternate, "model")))


ORIGINAL = Program(switch_gains.Panel, switch_gains.METHODS, "P184_zero", "switch")
INDIVIDUAL = Program(resolvent_gains.Panel, resolvent_gains.METHODS, "P188_late",
                     "resolvent", (ORIGINAL,))
PROGRAMS = {p.folder:p for p in (ORIGINAL, INDIVIDUAL)}
NEW = ORIGINAL.names
ALL = (*NEW, *base.MAIN)


def cross(law, q, y, w, seq, t, split, source, direct, program=ORIGINAL):
    design = program.design.from_bins(law, q, y, t)
    scores = {}
    logs = []
    for block in range(3):
        use = split == block
        mass = w[use].sum()/w.sum()
        estimates, stats = design.part(use).apply(q[use], y[use], t, seq[use], w[use],
                                                 [155, block])
        for key, z in estimates.items():
            scores[key] = scores.get(key, 0.) + mass*z
        logs.extend(dict(source=source, block=block, mass=mass, **line) for line in stats)
    np.testing.assert_allclose(scores.pop("direct"), direct, atol=1.e-10, rtol=1.e-9)
    np.testing.assert_allclose(scores["model"], np.average(design.prior.expected, axis=0, weights=w),
                               atol=1.e-10, rtol=1.e-9)
    if source == program.sources[1]:
        scores = {k:scores[k] for k in (program.primary,program.alternate,"model")}
    return {program.alias(source, name): result for name, result in scores.items()}, logs


def fit(b, inputs, y, w, seq, t, program=ORIGINAL):
    n = b.dist.n
    y, w = yardstick.vector(y, n), yardstick.vector(w, n)
    seq = np.asarray(seq)
    r = b.simple["mix"]
    if (np.any(w <= 0.) or seq.shape != (n,) or not np.isfinite(t)
            or not np.isfinite(seq).all() or len(inputs["P15"]) != n):
        raise ValueError("Invalid calibration panel")
    probe, _, warped = inner(b.dist, r, t, inputs, y, w, seq)
    rows = yardstick.crossfit(b, y, w, t, seq)
    q = base.menu(rows, warped, t)
    scores, _ = base.cross_tables(b.dist, r, y, w, seq, q, t)
    scores["P145_law"] = base.price_design(b.dist, warped, q, y, w, t)
    split = block_split(seq)
    info = []
    for name, law in zip(program.sources, (warped, b.dist)):
        result, logs = cross(law, q, y, w, seq, t, split, name, scores["P145_observed"], program)
        scores.update(result)
        info.extend(logs)
    if set(scores) != set((*program.names, *base.MAIN)):
        raise ValueError("Missing gain estimates")
    plans = {key: base.plan(score) for key, score in scores.items()}
    # Keep the existing P145 law decision. Express its high gains on the
    # same unconditional scale as every other method when reporting.
    measure = (.5*scores["P145_observed"] + .25*scores[program.primary+"_pool_model"]
               + .25*scores[program.primary+"_model"])
    freq = np.average(.5*(y >= t) + .25*(1.-b.dist.prob(t)) + .25*(1.-warped.prob(t)),
                      weights=w)
    np.testing.assert_allclose(measure, scores["P145_law"]*np.array([[1.], [freq]]),
                               atol=1.e-10, rtol=1.e-9)
    scores["P145_law"] = measure
    predictor = yardstick.fit(b, y, t, w)
    report = []
    for name, (a, c, s) in plans.items():
        i, j = max(0, a), max(0, c)
        ma, hi = (1.-s)*scores[name][:, i]+s*scores[name][:, j]
        report.append(dict(method=name, n=n, sequences=len(np.unique(seq)),
                           high_n=int((y >= t).sum()), high_groups=len(np.unique(seq[y >= t])),
                           first=base.NAMES[i], second=base.NAMES[j], share=s, gain=ma, high_gain=hi))
    return Panel(predictor, probe, scores, t, plans), report, info
