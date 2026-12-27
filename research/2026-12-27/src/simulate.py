"""Run the fixed CPU experiment and keep synthetic trial summaries locally."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

import links as L


def simulate(j, m, reps, native, seed=L.SEED):
    _, _, a = L.POINTS[j]
    rng, shifts = L.streams(m, j, seed)
    means = np.empty((reps, 4))
    stats = np.empty((reps, 2, 4), dtype=np.int8)
    for start in range(0, reps, L.BATCH):
        n = min(L.BATCH, reps - start)
        sl = slice(start, start + n)
        arrays = L.generate(rng, n, m, a)
        means[sl] = L.posterior(*arrays, a, native)
        uv = shifts.integers(0, m, (n, 2))
        for k, name in enumerate(L.DESIGNS):
            stats[sl, k] = L.diagnostics(arrays[0], uv, name, native)
    if not np.all(np.abs(means) <= 1) or not np.all((0 <= stats) & (stats <= 4)):
        raise ArithmeticError("simulation diagnostics out of range")
    return means, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, help="new local directory for compressed synthetic summaries")
    args = p.parse_args()
    args.cache.mkdir(exist_ok=False, parents=True)
    native = L.Native()
    start = time.monotonic()
    for m, reps in L.SIZES.items():
        for j, (label, _, _) in enumerate(L.POINTS):
            t = time.monotonic()
            means, stats = simulate(j, m, reps, native)
            f = args.cache / f"{label}-{m}.npz"
            np.savez_compressed(f, posterior=means, diagnostics=stats)
            digest = hashlib.sha256(means.tobytes() + stats.tobytes()).hexdigest()
            print(label, m, reps, digest, round(time.monotonic() - t, 2), "s", flush=True)
    print("complete", round(time.monotonic() - start, 2), "s", flush=True)


if __name__ == "__main__":
    main()
