"""Same-event nuisance learning using only the single-record waveform at prediction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments import wave_heads as heads


def interval(r, counts):
    """For each row, average distance below and above two other peers' interval."""
    r = np.asarray(r, dtype=float)
    counts = np.asarray(counts)
    if (r.ndim != 1 or counts.ndim != 1 or counts.dtype.kind not in "iu" or not len(counts)
            or counts.min() < 3 or counts.sum() != len(r) or not np.isfinite(r).all()):
        raise ValueError("Invalid triple groups")
    # Within each sorted event the lower peer x_j has n-1-j possible larger partners.
    # Symmetrically, an upper peer x_j has j smaller partners. Ties contribute zero.
    # Running weighted gap sums avoid subtraction of nearly equal large sums.
    out = np.empty((len(r), 2))
    start = 0
    for m in counts:
        z = r[start:start+m]
        order = np.argsort(z, kind="stable")
        gaps = np.diff(z[order])
        rank = np.arange(m, dtype=float)
        # For the cut after j, C(j+1,2) pairs fall wholly below and C(m-j-1,2)
        # wholly above it. Sum each traversed gap, including gaps of length zero.
        mass = rank[1:] * (rank[1:]-1) / ((m-1)*(m-2))
        out[start+order, 0] = np.r_[np.cumsum(gaps[::-1]*mass)[::-1], 0.]
        out[start+order, 1] = np.r_[0., np.cumsum(gaps*mass)]
        start += m
    return out


def training_matrix(view, groups, arm):
    ix = groups.ids(arm)
    return view.features(ix, "Z"), view.amp(ix), groups.weight


@dataclass
class Encoder:
    amplitude: object
    center: float
    distances: object
    constant: np.ndarray

    def transform(self, z, a):
        if len(z) != len(a) or a.ndim != 1:
            raise ValueError("Unequal feature and amplitude lengths")
        h = np.zeros(len(a)) if self.amplitude is None else heads.predict(self.amplitude, z)-self.center
        d = (np.zeros((len(a), 2)) if self.distances is None
             else np.maximum(0., heads.predict(self.distances, z)))
        return np.column_stack((h, a-h, d))


def fit_encoder(view, pairs, triples, arm, seed, k, folder=None, iterations=None):
    """Fit two stages on disjoint E sequences. Labels cannot enter these feature calls."""
    if len(np.intersect1d(pairs.rows, triples.rows)):
        raise ValueError("Nuisance and distance training roles must be separate")
    fit_h, fit_d = None, None
    center = 0.
    if len(pairs.rows):
        z, a, w = training_matrix(view, pairs, arm)
        independent = arm == "ordinary"
        fit_h = heads.model("RMSE" if independent else "QueryRMSE", seed+40+k, 6,
                            240 if iterations is None else iterations, .06, bootstrap=False)
        kwargs = dict(sample_weight=w) if independent else dict(group_id=pairs.group, group_weight=w)
        fit_h.fit(z, a, **kwargs)
        center = float(np.average(heads.predict(fit_h, z), weights=w))
    encoder = Encoder(fit_h, center, None, np.zeros(2))
    if len(triples.rows):
        z, a, w = training_matrix(view, triples, arm)
        r = encoder.transform(z, a)[:, 1]
        if arm == "ordinary":
            offset = r-np.average(r, weights=w)
            targets = np.maximum(0., np.column_stack((-offset, offset)))
        else:
            targets = interval(r, triples.counts)
        fit_d = heads.model("MultiRMSE", seed+50+k, 6,
                            200 if iterations is None else iterations, .06, bootstrap=False)
        fit_d.fit(z, targets, sample_weight=w)
        encoder.constant = np.average(targets, axis=0, weights=w)
        encoder.distances = fit_d
    if folder is not None:
        for name, m in (("h", fit_h), ("distance", fit_d)):
            if m is not None:
                m.save_model(str(folder / f"model_{name}_{k}.cbm"))
    return encoder


def diagnostics(view, encoder, triple):
    """Unseen training sequences only. Evaluate every fit against physical peers."""
    log = dict(amplitude=encoder.amplitude is not None, distance=encoder.distances is not None,
               center=encoder.center, null=encoder.constant.tolist(), events=len(triple.counts),
               rows=len(triple.rows))
    if not len(triple.rows):
        return log
    z, a, w = training_matrix(view, triple, "pair")
    pred = encoder.transform(z, a)
    observed = interval(pred[:, 1], triple.counts)
    for key, estimate in (("pred", pred[:, 2:]), ("constant", encoder.constant)):
        err = observed-estimate
        log[f"{key}_mse"] = np.average(err**2, axis=0, weights=w).tolist()
        log[f"{key}_signed"] = float(np.average((err[:, 0]-err[:, 1])**2, weights=w))
    for key, signal in (("before", a), ("after", pred[:, 1])):
        means = np.add.reduceat(signal, np.cumsum(triple.counts)-triple.counts)/triple.counts
        dev = signal - np.repeat(means, triple.counts)
        log[f"{key}_var"] = float(np.average(dev**2, weights=w))
    return log


def encode(view, sample, plan, arm, folder=None, iterations=None):
    """Outputs in E, P, T order. E is cross-fit. P and T average the inner models."""
    fit = np.full((len(sample.e), 4), np.nan, dtype="f4")
    logs, encoders = [], []
    for k in range(3):
        ix = sample.block == k
        ids = sample.e[ix]
        h = plan[((k+1) % 3, 2)]
        d = plan[((k+2) % 3, 3)]
        if (not len(ids) or len(np.intersect1d(ids, h.rows)) or len(np.intersect1d(ids, d.rows))):
            raise ValueError("Leaking or missing inner holdout")
        enc = fit_encoder(view, h, d, arm, sample.seed, k, folder, iterations)
        encoders.append(enc)
        fit[ix] = enc.transform(view.features(ids, "Z"), view.amp(ids))
        logs.append(diagnostics(view, enc, plan[(k, 3)]))
    rest = np.r_[sample.p, sample.t]
    hold = np.empty((len(rest), 4), dtype="f4")
    for start in range(0, len(rest), 16384):
        ids = rest[start:start+16384]
        z, a = view.features(ids, "Z"), view.amp(ids)
        hold[start:start+len(ids)] = np.mean([enc.transform(z, a) for enc in encoders], axis=0)
    values = np.vstack((fit, hold))
    if not np.isfinite(values).all() or np.any(values[:, 2:] < 0.):
        raise ArithmeticError("Invalid out-of-sample representation")
    return values, logs
