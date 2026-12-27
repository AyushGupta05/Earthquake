"""Posterior and protected MAE for one uniformly shifted pair of indexed lists."""
from __future__ import annotations

import csv
import hashlib
import io
from math import log, pi, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp, ndtr, roots_hermitenorm, roots_legendre

from experiments.wave_boundary import TILT

ROOT = Path(__file__).resolve().parents[1]
PLAN = "0a913d7b8933aefe244d53ef5e056d22f71038ebb18b2300f37776a8583e2049"
RESULT = ROOT/"results"/"wave"/"cycle.csv"
SIZES = (256, 4096, 65536)
VALUES = (-1.25, -.825, 0., .825)
TRIALS, BATCH, SEED = 4096, 16, 271226


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def correlations(left, right, noise, other):
    """Two circular correlations. Axis 1 indexes trial shifts of the right list."""
    if (left.ndim != 2 or left.size == 0 or
            any(a.shape != left.shape for a in (right, noise, other))):
        raise ValueError("Expected four nonempty lists per trial")
    n = left.shape[1]
    x, y, a, b = map(np.fft.rfft, (left, right, noise, other))
    signal = np.fft.irfft(x.conj()*x+y.conj()*y, n=n)
    random = np.fft.irfft(x.conj()*b+a.conj()*y, n=n)
    require(np.isfinite(random).all() and np.isfinite(signal).all(), "Nonfinite correlations")
    require(np.max(np.abs(signal-np.rint(signal))) < 1e-6, "Unresolved integer correlation")
    return np.rint(signal), random


def posterior(scores):
    """Posterior sign mean after marginalizing the unknown shift under equal priors."""
    return np.tanh((logsumexp(scores, axis=1)-logsumexp(-scores, axis=1))/2)


def moments(beta, nodes):
    """Single-pair log likelihood mean and variance under correct assignment."""
    x, w = roots_hermitenorm(nodes)
    w = w/sqrt(2*pi)
    u = beta*(x+beta)
    z = u-np.logaddexp(u, -u)+log(2.)
    mu = np.sum(z*w)
    return np.array([2*mu, 2*np.sum((z-mu)**2*w)])


def conditional(v, tilt, nodes):
    """Integrate both errors for one context. Magnitudes follow the fixed test law."""
    v = np.asarray(v, float)
    if v.ndim != 1 or v.size == 0 or np.any(abs(v) > 1.) or not np.isfinite(v).all():
        raise ValueError("Posterior context mean must be in [-1,1]")
    rho = np.exp(tilt)/99.

    def density(x):
        return ((1+v)*np.exp(-.5*(x-.25)**2)+(1-v)*np.exp(-.5*(x+.25)**2))/(2*sqrt(2*pi))

    def mass(x):
        return ((1+v)*ndtr(x-.25)+(1-v)*ndtr(x+.25))/2

    def below(x):
        return rho*density(x-2.5) < density(x)

    lower, upper = np.full_like(v, 2.), np.full_like(v, 4.)
    require(below(lower).all() and not below(upper).any(), "Median not bracketed")
    for _ in range(55):
        k = (lower+upper)/2
        take = below(k)
        lower = np.where(take, k, lower)
        upper = np.where(take, upper, k)
    k = (lower+upper)/2
    x, weights = roots_legendre(nodes)
    d = (k+11)/2
    a = k+(x[:, None]-1)*d
    g = d*rho*np.sum(weights[:, None]*density(a-2.5)**2/density(a), axis=0)
    body = 1.05-1.025*mass(k)+rho*g/40
    high = .05+1.05*mass(k-2.5)-g/20
    return np.array([.99*body+.01*high, high])


def evaluate(w, nodes):
    """Average over the deployment context and compute the optimized weighted excess."""
    f = float(TILT)
    r, t = (conditional(w, f, nodes)+conditional(-w, f, nodes))/2
    ref, high = conditional(np.zeros(1), 0., nodes)
    return np.array([r, t, r-ref+np.expm1(f)/100*(t-.95*high)])


def simulated(n):
    rng = np.random.default_rng([SEED, n])
    beta = np.sqrt((log(n)+np.asarray(VALUES)*sqrt(2*log(n)))/n)
    w = np.empty((len(VALUES), TRIALS))
    require(TRIALS % BATCH == 0, "Need complete batches")
    for start in range(0, TRIALS, BATCH):
        z = 2*rng.integers(2, size=(2, BATCH, n), dtype=np.int8)-1
        noise = rng.standard_normal(size=(2, BATCH, n))
        a, b = correlations(*z, *noise)
        for j, t in enumerate(beta):
            w[j, start:start+BATCH] = posterior(t*(t*a+b))
    require(np.isfinite(w).all() and np.max(abs(w)) <= 1, "Bad posterior")
    return beta, w


def summarize(n, t, beta, w):
    d, v = n*moments(beta, 128)
    alt = n*moments(beta, 64)
    quad = abs(np.array([d, v])-alt).max()
    require(quad < 2e-9 and v > 0., "Unresolved likelihood moments")
    q = ndtr((d-log(n))/sqrt(v))
    score = evaluate(abs(w), 144)
    discrepancy = np.max(abs(score-evaluate(abs(w), 96)))
    require(discrepancy < 5e-11, "Unresolved policy integrals")
    r, h, gap = score
    # rho <= beta^2 in the uniform full-matching second moment calculation.
    tv_bound = min(1., sqrt(2)*beta/(1-beta**4)**1.5)
    row = dict(beta=beta, infinite_q=ndtr(t), finite_q=q,
               uniform_error_lower=(1-tv_bound)/2, linked_error=ndtr(-beta*sqrt(2*n)))
    for key, item in (("abs_w", abs(w)), ("w2", w*w), ("error", (1-abs(w))/2),
                      ("overall", r), ("high", h), ("dual", gap),
                      ("calibration_check", w-w*w)):
        row[key] = np.mean(item)
        row[key+"_se"] = np.std(item, ddof=1)/sqrt(len(w))
    require(np.isfinite(list(row.values())).all(), "Invalid summary")
    return dict(n=n, t=t, trials=len(w), **{k: format(x, ".11g") for k, x in row.items()})


def calculate():
    plan = ROOT/"docs"/"wave-cycle-plan.md"
    require(hashlib.sha256(plan.read_bytes()).hexdigest() == PLAN, "Different simulation plan")
    output = io.StringIO(newline="")
    writer = None
    for n in SIZES:
        beta, w = simulated(n)
        for t, b, v in zip(VALUES, beta, w, strict=True):
            row = summarize(n, t, b, v)
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        print("Verified", n, file=sys.stderr, flush=True)
    return output.getvalue()


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.stdout.write(calculate())
    elif sys.argv[1:] == ["--verify"]:
        require(RESULT.read_bytes() == calculate().encode("ascii"), "Table differs at stored precision")
        print("Verified all simulated scenarios")
    else:
        raise SystemExit("Usage: python -m experiments.wave_cycle [--verify]")
