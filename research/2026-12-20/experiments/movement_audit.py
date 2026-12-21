"""P108. Audit ordered corrections against their own flat step and the fitted bank."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.fraction_audit import SOURCES, oracle
from experiments.fresh_fit import read, write
from experiments.matched_audit import assemble
from experiments.ordered_movement import GRID, Table, calibrate, ordering
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id
from experiments.scale_audit import forecasts, panels
from experiments.scale_fit import upper


STUDY = {
    "P108": (16, "proposal"), "locked": (16, "proposal"),
    "reverse": (16, "reverse"), "relative": (16, "relative"),
    "four": (4, "proposal"), "sixty_four": (64, "proposal"),
}
PRINCIPAL = ("P108", "adaptive", "locked", "unrestricted")


def learn(a, b, y, w, t, design=STUDY):
    """No evaluation rows here. Each alternative uses its own cap and priority."""
    fits, info = {}, []
    for name, (bins, order) in design.items():
        cap = upper(a, b, t, name == "locked")
        table, facts = calibrate(a, cap, b, y, w, t, order, bins, audit=name == "P108")
        fits[name] = table.export()
        if name == "P108":
            half = table.predict(a, cap, b, kind="flat")
            new = table.predict(a, cap, b)
            gain = np.sum(w*(abs(half-y)-abs(new-y)))
            if abs(gain-facts["half_gain"]) > 1.e-9*np.sum(w):
                raise ArithmeticError("Half-step gain mismatch")
        info.append(dict(method=name, training_weight=float(np.sum(w)), **facts,
                         **{"train_"+k: v for k, v in ordering(table, a, cap, b, y, w).items()}))
    return fits, info


def restore(data, ident, t):
    if data["id"] != ident or set(data["fits"]) != set(STUDY):
        raise ValueError("Incomplete or incorrect panel")
    tables = {name: Table.restore(state) for name, state in data["fits"].items()}
    for key, table in tables.items():
        count, order = STUDY[key]
        if table.threshold != t or table.order != order or len(table.ends) >= count:
            raise ValueError("Unexpected table design")
    return tables


def apply(tables, r, v, t):
    u = upper(r, v, t)
    x = {name: table.predict(r, upper(r, v, t, name == "locked"), v)
         for name, table in tables.items()}
    op = tables["P108"]
    x.update(adaptive=op.predict(r, u, v, op.adaptive),
             adaptive_flat=op.predict(r, u, v, op.adaptive, "flat"),
             halfway=op.predict(r, u, v, kind="halfway"),
             unrestricted=op.predict(r, u, v, kind="unrestricted"))
    if any(((x["locked"] >= z) != (r >= z)).any() for z in (3.95, 4., t-.05, t)):
        raise ArithmeticError("A locked threshold changed")
    if any(not np.isfinite(z).all() or (z < r).any() or (z > u).any() for z in x.values()):
        raise ArithmeticError("Unprotected estimate")
    return x


def assess(table, r, u, v, y):
    high = y >= table.threshold
    old = abs(r-y)
    previous = r
    for k in range(0, len(GRID), 2):
        x = table.predict(r, u, v, k)
        flat = table.predict(r, u, v, k, "flat")
        delta = abs(x-y)-old
        base = abs(flat-y)-old
        transfer = float(np.sum((x-flat)[high]))
        if ((x < previous).any() or (delta[high] > 0.).any() or
                abs(np.sum((base-delta)[high])-transfer) > 1.e-10*len(y)):
            raise ArithmeticError("Ordered path or high-label identity failed")
        yield dict(level=GRID[k], n=len(y), high=int(high.sum()), flat=base.sum(),
                   ordered=delta.sum(), saving=base.sum()-delta.sum(),
                   moved=(x-r).sum(), transfer=transfer, flat_high=base[high].sum(),
                   ordered_high=delta[high].sum(), matched=(x == flat).sum(),
                   moved_flat=(flat-r).sum())
        previous = x


def evaluate(first, second, y, w, t, r, v, labels, folder, ident):
    fits, info = learn(first, second, y, w, t)
    path = folder/("f"+str(ident["fold"])+"_"+str(ident["seconds"])+".json")
    write(path, dict(id=ident, fits=fits))
    digest = file_id(path)
    tables = restore(read(path), ident, t)
    pred = apply(tables, r, v, t)
    for i in np.linspace(0, len(r)-1, min(7, len(r)), dtype=int):
        single = apply(tables, r[i:i+1], v[i:i+1], t)
        if any(single[name][0] != z[i] for name, z in pred.items()):
            raise ArithmeticError("Batch dependence")
    # Held-out labels enter the diagnostics only after applying the serialized tables.
    for row in info:
        key = row["method"]
        cap = upper(r, v, t, key == "locked")
        obs = ordering(tables[key], r, cap, v, labels, np.ones(len(labels)))
        row.update(**ident, sha256=digest, **{"test_"+k: val for k, val in obs.items()})
    levels = [{**ident, **line} for line in assess(tables["P108"], r, upper(r, v, t), v, labels)]
    return pred, info, levels


def summary(rows):
    frame = pd.DataFrame(rows)
    keys = ["catalogue", "scale", "models", "seconds"]
    z = frame.groupby(keys+["level"], as_index=False).sum(numeric_only=True).drop(columns="fold")
    areas = []
    for key, part in z.groupby(keys):
        b = part.sort_values("level")
        np.testing.assert_array_equal(b.level.to_numpy(), GRID[::2])
        if b.n.nunique() != 1 or b.high.nunique() != 1 or b.high.min() <= 0:
            raise ArithmeticError("Inconsistent test support")
        f = (b.saving/b.n).to_numpy()
        g = (b.transfer/b.high).to_numpy()
        areas.append(dict(zip(keys, key), mean_area=np.sum(f[:-1]+f[1:])/32.,
                          high_area=np.sum(g[:-1]+g[1:])/32.,
                          better_all=int((f[1:-1] > 0.).sum()),
                          worse_high=int((g[1:-1] < 0.).sum()),
                          better_both=int(((f[1:-1] >= 0.) & (g[1:-1] > 0.)).sum())))
    return z, pd.DataFrame(areas)


def controls(root, tag, scale, n, ctx, r, v, refs):
    """Require the full matched audit for the five-member control."""
    for name, stem in SOURCES.items():
        with np.load(root/tag/f"{stem}_{n}_{scale}"/"predictions.npz") as z:
            refs[name] = z[name]
    if n == 5:
        other, original, choices, _ = assemble(root, tag, scale)
        np.testing.assert_array_equal(r, original["mix"])
        np.testing.assert_array_equal(v, original["P69"])
        for name in ("y", "ev", "seq", "fold", "high"):
            np.testing.assert_array_equal(ctx[name], other[name])
        for key in ("ABCDE",) if scale == "archive" else ("ABCDE", "ABCFG"):
            for suffix in ("", "_pool", "_mean"):
                refs[key+suffix] = choices[key+suffix]
    t = CUTOFF[tag]
    cap = np.column_stack([upper(r[:, j], v[:, j], t) for j in range(len(DURATIONS))])
    refs.update(full=cap, half=np.clip(r+.5*(cap-r), r, cap))


def run(root, original, dest, tag, scale, n):
    ctx, refs, r, v = forecasts(root, tag, scale, n)
    if n not in (5, 15):
        raise ValueError("Require the reference mixture")
    controls(root, tag, scale, n, ctx, r, v, refs)
    y, t = ctx["y"], CUTOFF[tag]
    folder = root/tag/f"movement_{n}_{scale}"
    folder.mkdir(exist_ok=True)
    facts = dict(catalogue=tag, scale=scale, models=n)
    pred, designs, levels = {}, [], []
    count = np.zeros(r.shape, int)
    for role, old, other, owner in panels(root, original, tag, scale, n, ctx, refs):
        ix, te = role.panel, role.test
        for j, seconds in enumerate(DURATIONS):
            ident = dict(**facts, seconds=seconds, fold=role.testfold, source=owner)
            x, rows, steps = evaluate(old[:, j], other[:, j], y[ix], role.weights, t,
                                      r[te, j], v[te, j], y[te], folder, ident)
            designs.extend(rows)
            levels.extend(steps)
            count[te, j] += 1
            for name, values in x.items():
                if name not in pred:
                    pred[name] = np.full(r.shape, np.nan)
                pred[name][te, j] = values
        print(tag, n, scale, role.testfold, "verified", flush=True)
    if (count != 1).any() or not all(np.isfinite(z).all() for z in pred.values()):
        raise ArithmeticError("Missing predictions")
    curves, areas = summary(levels)
    hindsight = []
    for j, d in enumerate(DURATIONS):
        m, b = r[:, j], v[:, j]
        for locked in (False, True):
            group = {name: val[:, j] for name, val in pred.items() if (name == "locked") == locked}
            stats = oracle(m, upper(m, b, t, locked), y, t, group)
            hindsight.extend({**facts, "seconds": d, **row} for row in stats)
        path = curves[(curves.seconds == d) & (curves.level == .5)].iloc[0]
        direct = abs(refs["half"][:, j]-y)-abs(pred["P108"][:, j]-y)
        np.testing.assert_allclose([path.saving/path.n, path.transfer/path.high],
                                   [direct.mean(), direct[ctx["high"]].mean()], atol=1.e-12, rtol=0.)
    refs["adaptive_flat"] = pred.pop("adaptive_flat")
    save(folder, "predictions", **{k: pred[k] for k in PRINCIPAL})
    directory = dest/str(n)/scale
    report(tag, scale, ctx, refs, pred, dict.fromkeys(pred, n), directory, PRINCIPAL)
    for stem, rows in (("oracle", hindsight), ("design", designs), ("levels", levels),
                        ("curve", curves), ("area", areas)):
        pd.DataFrame(rows).to_csv(directory/f"{tag}_{stem}.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=(*THRESHOLDS, "ceed_local"))
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    parser.add_argument("--models", choices=(5, 15), type=int, required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--original", type=Path, default=Path("results"))
    parser.add_argument("--dest", type=Path, default=Path("results/movement"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for catalogue in args.tags:
            run(args.root, args.original, args.dest, catalogue, args.scale, args.models)
