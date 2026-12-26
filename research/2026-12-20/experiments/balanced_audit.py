"""P117. Replay a recorded event assignment with the chosen model bank."""
import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.balanced_split import audit
from experiments.bank_report import report
from experiments.decision import CUTOFF
from experiments.ray_audit import endpoints, sequence_metrics
from experiments.ray_split import TAGS, membership


def run(root, tag, stage, models, destination, split, sequences):
    ctx, r, v = endpoints(root, tag, stage, models)
    coins = membership(ctx["ev"], json.loads(split.read_text())[tag])
    old = membership(ctx["seq"], json.loads(sequences.read_text())[tag])
    prob = .05/(6 if tag == "ceed_local" else 30)
    out, records = audit(ctx, r, v, coins, old, CUTOFF[tag], prob)
    metrics = [row for name, q in out.items() for row in sequence_metrics(ctx, r, q, name)]
    dest = destination/str(models)/stage
    dest.mkdir(exist_ok=True, parents=True)
    for key, rows in (("transfers", records), ("sequences", metrics)):
        data = pd.DataFrame(rows).assign(catalogue=tag, models=models, scale=stage)
        data.to_csv(dest/f"{tag}_{key}.csv", index=False, float_format="%.17g")
    counts = {name: models for name in out}
    report(tag, stage, ctx, {"mix": r, "proposal": v}, out, counts, dest, list(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", choices=TAGS, nargs="+")
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results/balance"))
    p.add_argument("--split", type=Path, default=Path("results/balance/events.json"))
    p.add_argument("--sequences", type=Path, default=Path("results/rays/split.json"))
    p.add_argument("--scale", choices=("pilot", "archive", "full"), required=True)
    p.add_argument("--models", type=int, choices=(5, 15), required=True)
    a = p.parse_args()
    with threadpool_limits(1):
        for dataset in a.tags:
            print(dataset, a.scale, a.models, flush=True)
            run(a.root, dataset, a.scale, a.models, a.dest, a.split, a.sequences)
