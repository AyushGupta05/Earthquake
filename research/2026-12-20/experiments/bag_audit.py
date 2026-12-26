"""P127. Use a training-only five-second pool to group the moving records."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bag_policy import ALL, predict, train, validate
from experiments.bank_report import report
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.fold_fraction import Frontier as Constant
from experiments.fraction_audit import oracle
from experiments.fresh_fit import read, write
from experiments.mixture_audit import verify_split
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id
from experiments.scale_audit import forecasts, panels
from experiments.time_audit import assignments, bank_data, pool_reference

KEYS = ("P127", "paired", "current", "constant", "half", "whole")


def restore(path, identity, t):
    z = read(path)
    if z["protocol"] != 127 or z["identity"] != identity or z["threshold"] != t:
        raise ValueError("Unknown profile")
    return validate(z["tables"])


def procedure(path, identity, t, cal, test):
    seed = 127000+10*identity["fold"]+identity["seconds"]
    tables, log = train(*cal, t, seed)
    if identity["seconds"] == 5:
        np.testing.assert_array_equal(tables["P127"], tables["current"])
    write(path, dict(protocol=127, identity=identity, threshold=t,
                     tables={k: x.tolist() for k, x in tables.items()}))
    active = restore(path, identity, t)
    r, v = test
    out = predict(r, v, t, active)
    for k in active:
        np.testing.assert_array_equal(tables[k], active[k])
    for i in np.linspace(0, len(r)-1, min(16, len(r)), dtype=int):
        single = predict(r[i:i+1], v[i:i+1], t, active)
        if any(single[k][0] != out[k][i] for k in out):
            raise ArithmeticError("Different one-row predictions")
    digest = file_id(path)
    return out, [dict(**identity, **row, sha256=digest) for row in log]


def hindsight(ctx, r, out, t):
    y = ctx["y"]
    for j, d in enumerate(DURATIONS):
        x, u = r[:, j], out["whole"][:, j]
        best = Constant(x, u, y, y >= t, ctx["fold"])
        group = {name: pred[:, j] for name, pred in out.items()}
        for line in oracle(x, u, y, t, group):
            name = line["method"]
            fit = best.best(group[name])
            cost = np.mean(abs(group[name]-y))
            lower, upper = fit.lower-cost, fit.mae-cost
            if upper > -line["signed_gap"]+1.e-10:
                raise ArithmeticError("A single fraction beat the oracle")
            if name in ("half", "whole", "constant") and upper > 1.e-10:
                raise ArithmeticError("Missed a feasible fraction")
            yield dict(seconds=d, **line, fold_lower=lower, fold_upper=upper,
                       fold_pass=lower > 1.e-7, material=lower > 1.e-4,
                       matched=fit.saving, **{f"alpha_{k}": a for k, a in zip(best.groups, fit.alpha)})


def run(root, results, tag, scale):
    start = monotonic()
    ctx, refs, old, proposal = forecasts(root, tag, scale, 15)
    t, y = CUTOFF[tag], ctx["y"]
    r = old.astype(float)
    vs = {6: refs["eqdgr"].astype(float), 15: proposal.astype(float)}
    risks = {n: {name: np.full_like(r, np.nan) for name in ALL} for n in vs}
    logs = {n: [] for n in vs}
    directory = root/tag/f"bags_{scale}"
    directory.mkdir(exist_ok=True, parents=True)
    roles, uid = assignments(root, tag, ctx, t, scale)
    source = panels(root, results, tag, scale, 15, ctx, refs)
    seen = np.zeros(len(y), dtype=int)
    for ref_role, (role, base, compact, owner) in zip(roles, source, strict=True):
        verify_split(ctx, role)
        ix, te, k = role.panel, role.test, role.testfold
        if k != ref_role.testfold:
            raise ValueError("Unmatched folds")
        for name in ("panel", "test", "weights"):
            np.testing.assert_array_equal(getattr(role, name), getattr(ref_role, name))
        (pool, _, train_r, eq), test = bank_data(root, tag, role, scale, r, vs[6], uid)
        np.testing.assert_array_equal(train_r, base)
        np.testing.assert_array_equal(pool_reference(test[0], tag), refs["pool"][te])
        np.testing.assert_array_equal(test[1], r[te])
        np.testing.assert_array_equal(test[2], vs[6][te])
        teacher = pool_reference(pool, tag).astype(float)
        del pool, test
        for n, current in ((6, eq), (15, compact)):
            for j, d in enumerate(DURATIONS):
                identity = dict(catalogue=tag, scale=scale, models=n, fold=k, seconds=d, source=owner)
                training = base[:, j], current[:, j], teacher[:, j], teacher[:, -1], y[ix], role.weights
                path = directory/f"n{n}_f{k}_{d}.json"
                out, records = procedure(path, identity, t, training, (r[te, j], vs[n][te, j]))
                logs[n].extend(records)
                for name, z in out.items():
                    risks[n][name][te, j] = z
        seen[te] += 1
        print(tag, scale, k, "checked", round(monotonic()-start, 2), flush=True)
    if (seen != 1).any():
        raise ArithmeticError("Incomplete or overlapping assignments")
    rivals = {k: refs[k] for k in ("mix", "eqdgr", "P58", "pool", "free15") if k in refs}
    other = root/tag/f"retained_15_{scale}"/"predictions.npz"
    if other.is_file():
        with np.load(other) as data:
            rivals["P122"] = data["P122"]
    high = y >= t
    for n, out in risks.items():
        if any(not np.isfinite(v).all() or
               (abs(v[high]-y[high, None]) > abs(r[high]-y[high, None])).any() for v in out.values()):
            raise ArithmeticError("Missing prediction or increased high-label error")
        np.testing.assert_array_equal(out["current"][:, -1], out["P127"][:, -1])
        data = list(hindsight(ctx, r, out, t))
        save(directory, f"predictions_{n}", P127=out["P127"])
        dest = results/"bags"/str(n)/scale
        reference = dict(rivals, mean_points=.5*(r+vs[n]))
        report(tag, scale, ctx, reference, out, dict.fromkeys(out, n), dest, KEYS)
        for code, rows in (("design", logs[n]), ("oracle", data)):
            pd.DataFrame(rows).to_csv(dest/f"{tag}_{code}.csv", index=False, float_format="%.17g")
    print(tag, scale, "finished", round(monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=(*THRESHOLDS, "ceed_local"))
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for tag in args.tags:
            run(args.root, args.results, tag, args.scale)
