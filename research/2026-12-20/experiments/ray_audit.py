"""P114. Evaluate a recorded split of the held-out earthquake sequences."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.decision import CUTOFF
from experiments.matched_audit import assemble
from experiments.metrics import event_avg
from experiments.ray_split import TAGS, membership, run_steps
from experiments.replay import DURATIONS
from experiments.scale_audit import forecasts


def endpoints(root, tag, scale, models):
    """Load only previously fixed proposals. Keep the declared model budget."""
    if models == 15:
        ctx, _, r, v = forecasts(root, tag, scale, 15)
    elif models == 5 and tag != "ceed_local":
        ctx, points, extras, _ = assemble(root, tag, scale)
        r, v = points["mix"], extras["ABCDE"]
    else:
        raise ValueError("Unknown network budget")
    return ctx, r.astype(float), v.astype(float)


def sequence_metrics(ctx, r, q, name):
    y, seq, high = (ctx[k] for k in ("y", "seq", "high"))
    for j, sec in enumerate(DURATIONS):
        err = abs(q[:, j]-y)
        delta = err-abs(r[:, j]-y)
        if name != "proposal" and np.any(delta[high] > 0.):
            raise AssertionError("A high label was harmed")
        all_d = event_avg(delta, seq)
        high_d = event_avg(delta[high], seq[high])
        yield dict(method=name, seconds=sec, all_sequence=all_d, high_sequence=high_d,
                   sequence_pass=all_d <= 0. and high_d < 0., moved=int(np.sum(q[:, j] != r[:, j])),
                   high_moved=int(np.sum(delta[high] < 0.)), high_harmed=int(np.sum(delta[high] > 0.)))


def run(root, tag, stage, models, dest, split):
    ctx, r, v = endpoints(root, tag, stage, models)
    bits = membership(ctx["seq"], json.loads(split.read_text())[tag])
    prob = .05/(30 if tag == "ceed_local" else 150)
    out, audits = run_steps(ctx, r, v, CUTOFF[tag], bits, prob)
    out["proposal"] = v
    out["unchanged"] = r
    for row in audits:
        row.update(models=models, catalogue=tag, scale=stage)
    lines = []
    for name, q in out.items():
        for row in sequence_metrics(ctx, r, q, name):
            row.update(models=models, catalogue=tag, scale=stage)
            lines.append(row)
        for j, d in enumerate(DURATIONS):
            if name in ("proposal", "unchanged"):
                continue
            rows = [a for a in audits if a["seconds"] == d and a["method"] == name]
            delta = abs(r[:, j]-ctx["y"])-abs(q[:, j]-ctx["y"])
            if sum(a["target_rows"] for a in rows) != len(delta):
                raise AssertionError("Not every row was evaluated once")
            np.testing.assert_allclose(sum(a["target_gain"] for a in rows),
                                       delta.sum(), rtol=1.e-11, atol=1.e-9)
    dest = dest/str(models)/stage
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("transfers", audits), ("sequences", lines)):
        pd.DataFrame(data).to_csv(dest/f"{tag}_{name}.csv", index=False, float_format="%.17g")
    # Unchanged forecasts require only the three reference models.
    counts = {name: (3 if name == "unchanged" else models) for name in out}
    report(tag, stage, ctx, {"mix": r}, out, counts, dest, list(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", choices=TAGS, nargs="+")
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results/rays"))
    p.add_argument("--split", type=Path, default=Path("results/rays/split.json"))
    p.add_argument("--scale", choices=("pilot", "archive", "full"), required=True)
    p.add_argument("--models", type=int, choices=(5, 15), required=True)
    a = p.parse_args()
    with threadpool_limits(1):
        for dataset in a.tags:
            print(dataset, a.models, a.scale, flush=True)
            run(a.root, dataset, a.scale, a.models, a.dest, a.split)
