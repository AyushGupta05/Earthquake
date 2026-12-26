"""P91. Search all nonempty two-input classes on the designated grids."""
import argparse
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.class_certificate import (GRIDS, certificate, grid_bank, inequalities,
                                           objectives, optimal_sets, verified)


def cases(grid, trials):
    A, B = grid[0], grid[-1]
    empty = [0]*len(grid)
    def mass(pairs):
        return [pairs.get(y, 0) for y in grid]

    def emit(name, x, menu, y=None):
        first, second = mass(x), empty if y is None else mass(y)
        yield name, (first, second), tuple(menu)
        yield name, (second, first), tuple(menu)

    cuts = grid[1:]
    switches = tuple(product(cuts, (10, 29, 31, 200)))
    yield from emit("range", {A:3, B:1}, switches)
    for a, m, b in combinations(grid, 3):
        delta = a+b-2*m
        if delta > 0:
            yield from emit("gap", {m:3*(b-a), b:delta}, ((m, 200), (b, 40)))
        elif delta < 0:
            yield from emit("gap", {a:-3*delta, m:b-a}, ((b, 200), (m, 40)))
        else:
            menu = tuple(product((m, b), (21, 24, 29, 31, 40, 50)))
            for c in grid:
                if c > b:
                    yield from emit("gap", {a:6, m:1, c:2}, menu)
                if c < a:
                    yield from emit("gap", {c:6, m:1, b:2}, menu)
    for m in grid[1:-1]:
        yield from emit("order", {A:1, m:2}, ((m, 20), (B, 70), (B, 180)), {A:6, B:1})
        yield from emit("order", {B:1}, ((m, 200), (B, 40)), {m:4})

    for r in (2, 6, 11):
        menu = tuple(product(cuts, (10, 10*r-1, 10*r+1, 200)))
        yield from emit("endpoints", {A:r+1, B:1}, menu, {A:r-1, B:1})
        yield from emit("endpoints", {A:10*r+1, B:10}, menu, {A:10*r-1, B:10})

    rng = np.random.default_rng(91)
    for _ in range(trials):
        law = rng.integers(0, 25, (2, len(grid)))
        law[:, 0] *= rng.integers(1, 12, size=2)
        yield "extra", law.tolist(), tuple(product(cuts, (10, 14, 20, 30, 40, 60, 110, 200)))


def audit(grid, trials=64):
    coords, bits, masks, expected, limits = grid_bank(grid)
    remaining = masks.copy()
    total = len(masks)
    digest = sha256()
    steps, saved, complete = [], {}, 0
    for i, (name, law, menu) in enumerate(cases(grid, trials)):
        cost = objectives(grid, coords, law, menu)
        chosen = optimal_sets(bits, remaining, cost)
        rejected = np.zeros(len(remaining), dtype=bool)
        for axis in range(2):
            bounds = limits[chosen, axis, :]
            # A common point makes this particular relaxed test feasible.
            active = np.flatnonzero((bounds[:, :, 0].max(1) > bounds[:, :, 1].min(1))
                                    & ~rejected)
            if not len(active):
                continue
            table = np.ascontiguousarray(bounds[active].reshape(len(active), -1))
            patterns, inv = np.unique(table, axis=0, return_inverse=True)
            fail = np.zeros(len(patterns), dtype=bool)
            for j, pattern in enumerate(patterns):
                z = certificate(grid, menu, tuple(map(int, pattern)))
                if z is None:
                    continue
                A = inequalities(grid, menu, pattern.reshape(-1, 2))
                if not verified(A, z):
                    raise ArithmeticError("Unverified dual")
                fail[j] = True
                digest.update(repr((i, axis, pattern.tolist(), z)).encode())
                if name not in saved:
                    row = active[np.flatnonzero(inv == j)[0]]
                    saved[name] = dict(grid=str(grid), phase=name, mask=int(remaining[row]),
                            axis=axis, law=str(law), menu=str(menu), interval=str(pattern.tolist()),
                            multipliers=str(z))
            rejected[active] = fail[inv]
        removed = remaining[rejected]
        if expected[removed-1].any():
            raise ArithmeticError("Rejected a class in the proposed positive family")
        digest.update(np.asarray(removed, dtype="<i8").tobytes())
        remaining = remaining[~rejected]
        complete += 1
        steps.append(dict(grid=str(grid), phase=name, tests=complete, total=total,
                predicted=int(expected.sum()), ruled_out=total-len(remaining),
                surviving=len(remaining), unresolved=len(remaining)-int(expected.sum()),
                digest=digest.hexdigest()))
        if len(remaining) == expected.sum():
            break
    return pd.DataFrame(steps), pd.DataFrame(saved.values()), remaining[~expected[remaining-1]]


def run(dest, trials):
    steps, examples = [], []
    for grid in GRIDS:
        table, rows, outstanding = audit(grid, trials)
        print(grid, table.iloc[-1].to_dict(), outstanding[:12], flush=True)
        steps.append(table)
        examples.append(rows)
    dest.mkdir(exist_ok=True, parents=True)
    pd.concat(steps).to_csv(dest/"class_certificates.csv", index=False)
    pd.concat(examples).to_csv(dest/"class_examples.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results"))
    parser.add_argument("--trials", type=int, default=64)
    args = parser.parse_args()
    if args.trials < 0:
        raise ValueError("Negative trial count")
    run(args.dest, args.trials)
