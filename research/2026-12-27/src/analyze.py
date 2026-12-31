"""Analyze all prespecified cells, writing only aggregate results."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

import links as L
from risk import Problem, evaluate


def write(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k: f"{v:.13g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def run(cache, output):
    measurements, alignments, conclusions = [], [], []
    for m, n in L.SIZES.items():
        verdicts = []
        for j, (point, D, a) in enumerate(L.POINTS):
            problem = Problem(D, a, L.TAU / math.sqrt(4 * m))
            with np.load(cache / f"{point}-{m}.npz", allow_pickle=False) as z:
                means, stats = z["posterior"], z["diagnostics"]
            if means.shape != (n, 4) or stats.shape != (n, 2, 4):
                raise ValueError("wrong trial count or panel dimensions")
            for k, design in enumerate(L.NAMES):
                key = dict(point=point, m=m, observations=4*m, trials=n, design=design)
                result = evaluate(problem, means[:, k], blank=design == "None")
                measurements.append({**key, **result})
                if design in L.DESIGNS:
                    verdicts.append(result["status"])
                    counts, retained, false, exact = stats[:, k].T
                    hist = np.bincount(counts, minlength=5) / n
                    alignments.append(dict(
                        **key, **{f"p_oracle_{s}": hist[s] for s in range(5)},
                        oracle_fraction=counts.mean() / 4, retained_fraction=retained.mean() / 4,
                        correct_fraction=(retained - false).mean() / 4,
                        any_error=np.mean(false > 0), exact_subset_and_links=exact.mean(),
                    ))
            print(point, m, "done", flush=True)
        yes, no = "feasible", "infeasible"
        conclusions.append(dict(
            m=m, selective_global=verdicts[0], selective_split=verdicts[1],
            broad_global=verdicts[2], broad_split=verdicts[3],
            predicted_reversal=int(verdicts == [yes, no, no, yes]),
            opposite_reversal=int(verdicts == [no, yes, yes, no]),
        ))
    output.mkdir(exist_ok=True, parents=True)
    for name, rows in (("finite", measurements), ("alignment", alignments), ("verdict", conclusions)):
        write(output / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.output)
