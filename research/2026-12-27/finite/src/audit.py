"""Secondary analysis of the frozen posterior draws and the two finite masks."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

import enclose

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import risk
import links

BUFFER = 1e-8
LOG_THRESHOLD = math.log(16/.05)


def verify_draws(cache):
    """Verify the original deterministic digests before analysis."""
    with (ROOT/"results"/"replay.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    expected = {(point, m): n for point in enclose.SETTINGS for m, n in links.SIZES.items()}
    if len(rows) != len(expected):
        raise ValueError("wrong number of frozen posterior files")
    for row in rows:
        key = row["point"], int(row["m"])
        n = expected.pop(key)
        with np.load(cache / f"{key[0]}-{key[1]}.npz", allow_pickle=False) as data:
            z, d = data["posterior"], data["diagnostics"]
            if z.shape != (n, 4) or d.shape != (n, 2, 4) or int(row["trials"]) != n:
                raise ValueError("incorrect length")
            if not np.all(np.abs(z) <= 1):
                raise ValueError("invalid posterior")
            if hashlib.sha256(z.tobytes()+d.tobytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"hash mismatch for {key}")
    if expected:
        raise ValueError("incomplete replay")


class Law:
    """Finite distribution of |posterior sign mean| and its call transform."""

    def __init__(self, z, mass):
        if (z.ndim != 1 or len(z) == 0 or z.shape != mass.shape
                or not np.all((z >= 0) & (z <= 1)) or not np.all(mass >= 0)
                or abs(mass.sum()-1) > 1e-10):
            raise ValueError("invalid folded posterior distribution")
        idx = np.argsort(z)
        self.z, self.w = z[idx], mass[idx]
        self.mass = np.r_[np.cumsum(self.w[::-1])[::-1], 0.]
        self.moment = np.r_[np.cumsum((self.w*self.z)[::-1])[::-1], 0.]

    def calls(self, t):
        k = np.searchsorted(self.z, t, side="right")
        return self.moment[k] - t*self.mass[k]


def deficit(source, target):
    """Directional deficiency for symmetric binary experiments."""
    thresholds = np.r_[0., source.z, target.z, 1.]
    values = .5*(target.calls(thresholds)-source.calls(thresholds))
    best = int(np.argmax(values))
    return float(values[best]), float(thresholds[best])


def channel(point, m, design, which):
    reliability = enclose.specifications(point, m, which)[-1]
    return Law(*enclose.distribution(m, design, reliability))


def directions(z, p, design, m):
    """Use original DKW radius and both channel brackets."""
    delta = risk.dkw(len(z))
    vals = np.sort(z)
    weak, mid, strong = (Law(*risk.shifted(vals, d)) for d in (-delta, 0, delta))
    bottom, top = (channel(p, m, design, k) for k in ("weak", "strong"))
    for name, a, b, c, d, x, y in [
        ("files_to_replacement", strong, bottom, weak, top, mid, bottom),
        ("replacement_to_files", top, weak, bottom, strong, top, mid),
    ]:
        lower, witness = deficit(a, b)
        upper, _ = deficit(c, d)
        plug, estimate_witness = deficit(x, y)
        if lower > plug+BUFFER or plug > upper+BUFFER:
            raise ArithmeticError("incorrect deficiency ordering")
        yield dict(point=p, m=m, design=design, direction=name,
                   lower95=max(0., lower-BUFFER), upper95=min(.5, upper+BUFFER),
                   witness95=witness, empirical_lower=plug,
                   empirical_witness=estimate_witness, radius=delta)


def regret(q, ref, t, scale_a, scale_b):
    """Optimal weighted risk minus reference, integrated over both bands."""
    low = (1-t)*scale_a*(1-q)
    high = ((1-t)*scale_a + t*scale_b)*q
    diff = low-high
    w = risk.WIDTH
    return (diff*(w-ref) - low*(w-ref)**2/w
            + risk.GAP*np.minimum(diff, 0)
            - w*diff**2/(4*np.maximum(low, high)))


def costs(z, p, t):
    """Conditional optimum psi_t at folded posterior z."""
    base, r, e, D = p.inside, p.outside, p.eps, p.D
    fixed = (t*risk.GAIN*p.baselines()[1]
             + regret(r, risk.median(r), t, (1-D)/(D*e), (1-D)/risk.TAIL))
    a = regret(base + e*z/2, risk.median(base), t, 1/e, D/risk.TAIL)
    b = regret(base - e*z/2, risk.median(base), t, 1/e, D/risk.TAIL)
    return fixed + .5*(a+b)


def test_null(z, p):
    """Mixture of 1,919 products for testing V <= 0 at the fixed target."""
    log_products = []
    compare = risk.Frontier(p, z, np.full(len(z), 1/len(z)))
    gap = 0.
    for j in range(101):
        t = j/100
        val = costs(z, p, t)
        gap = max(gap, abs(val.mean() - compare.value(t)))
        c = float(costs(1., p, t))
        if val.min() < c-BUFFER or gap > BUFFER/10:
            raise ArithmeticError("integrated loss failed cross-check")
        if c >= 0:
            log_products.extend([0.]*19)
            continue
        # Shift the payoff and lower endpoint down before forming each bet.
        # With this choice every factor is smaller than the unshifted one.
        ratio = (val-BUFFER)/(BUFFER-c)
        for k in range(1, 20):
            log_products.append(np.log1p((k/20)*ratio).sum())
    log_value = float(logsumexp(log_products)-math.log(101*19))
    return dict(log_e_value=log_value, log_threshold=LOG_THRESHOLD,
                above_threshold=int(log_value > LOG_THRESHOLD+BUFFER),
                max_cost_discrepancy=gap)


def run(cache, output):
    verify_draws(cache)
    output.mkdir(exist_ok=True, parents=True)
    with (output/"replacement.csv").open() as f:
        bounds = {(r["point"], int(r["m"]), r["design"]): r for r in csv.DictReader(f)}
    with (ROOT/"results"/"finite.csv").open() as f:
        original = {(row["point"], int(row["m"]), row["design"]): row
                    for row in csv.DictReader(f)}
    results, gaps, transfer = [], [], []
    for m in enclose.SIZES:
        for point, (D, a) in enclose.SETTINGS.items():
            p = risk.Problem(float(D), float(a), .25/math.sqrt(m))
            with np.load(cache / f"{point}-{m}.npz", allow_pickle=False) as data:
                samples = np.abs(data["posterior"])
            for design in enclose.MASKS:
                z = samples[:, links.NAMES.index(design)]
                old = original[point, m, design]
                if abs(.5*(1+z.mean()) - float(old["sign_accuracy"])) > 1e-11:
                    raise ValueError("posterior mismatch")
                fwd, rev = directions(z, point, design, m)
                gaps.extend([fwd, rev])
                cert = bounds[point, m, design]
                # Consequence of the Lipschitz bound, computed after the
                # distance audit. The extra BUFFER protects CSV rounding.
                lo = float(cert["lower"]) - .9*rev["upper95"] - BUFFER
                hi = float(cert["upper"]) + .9*fwd["upper95"] + BUFFER
                transfer.append(dict(point=point, m=m, design=design,
                                     lower95=lo, upper95=hi,
                                     sign=("pass" if hi < 0 else
                                           "fail" if lo > 0 else "unresolved")))
                score = test_null(z, p)
                results.append(dict(point=point, m=m, design=design,
                                    original=old["status"], **score))
                print(m, point, design, old["status"], round(score["log_e_value"], 3),
                      score["above_threshold"], flush=True)
    for label, table in [("distances", gaps), ("secondary", results), ("transfer", transfer)]:
        with (output / (label+".csv")).open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            for row in table:
                writer.writerow({k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.output)
