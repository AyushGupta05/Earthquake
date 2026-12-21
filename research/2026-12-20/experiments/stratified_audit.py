"""P118. Hindsight comparisons for a frozen P58 model at each deadline."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.compact import Compact, filename
from experiments.decision import CUTOFF
from experiments.forward_predict import PERIODS, info, load_base, verify_npz
from experiments.progress_audit import endpoints
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.screen import HEADS, read
from experiments.stratified_oracle import populations, solve
from experiments.transport_data import signature
from experiments.transport_predict import TAG


TRIO = ("mix", "pool", "eqdgr")
POSITIVE = ("P58_anchor", "P58_tilt")
POST = (*TRIO, "P58_anchor", "P58_unwarped")
FAMILIES = (*HEADS, "pool")


def verify_reference(points, q, y, w, t, targets):
    """Check P58 against the separate high and record-level aggregate ledger."""
    if (q.shape != (len(y), len(DURATIONS))
            or any(a.shape != q.shape or not np.isfinite(a).all() for a in points.values())
            or not np.isfinite(q).all() or sorted(targets.seconds) != list(DURATIONS)):
        raise ValueError("Incomplete forecast bank")
    weight = populations(y, t, w)
    for j, d in enumerate(DURATIONS):
        z = targets[targets.seconds == d].iloc[0]
        error = abs(q[:, j]-y)
        a = (weight*error[:, None]).sum(axis=0)
        b = (weight*abs(points["mix"][:, j]-y)[:, None]).sum(axis=0)
        np.testing.assert_allclose(a, [z.MAE, z.tail_MAE], rtol=2.e-10, atol=2.e-10)
        np.testing.assert_allclose(a-b, [z.d_MAE, z.d_tail], rtol=2.e-10, atol=2.e-10)


def source_data(root, results, tag, scale):
    local = tag == TAG
    if local and scale != "archive":
        raise ValueError("California uses archive layout")
    mode = "archive" if local else "prefix" if scale == "archive" else scale
    ctx, refs, _ = endpoints(root, tag, mode)
    y, fold = ctx["y"].astype(float), ctx["fold"]
    if sorted(np.unique(fold)) != list(range(5)):
        raise ValueError("Unknown evaluation folds")
    trained = scale != "archive"
    folder = root/"fresh"/scale/tag
    file = folder/"forecasts_matched.npz" if trained else (
        root/tag/("compact.npz" if local else "compact_prefix.npz"))
    with np.load(file) as z:
        np.testing.assert_array_equal(z["P58"], refs["P58"])
        points = {k: refs[k].astype(float) for k in TRIO}
        points.update({k: z[k].astype(float) for k in (*POSITIVE, "P58_unwarped")})
        if trained:
            for key in (*FAMILIES, "ordinary", "free15"):
                if key in points:
                    np.testing.assert_array_equal(points[key], z[key])
                points[key] = z[key].astype(float)
    if local:
        for key, hist in read(root/tag).items():
            value = median(hist).astype(float)
            if key in points:
                np.testing.assert_array_equal(points[key], value)
            points[key] = value
    mix = []
    for k in range(5):
        name = folder/f"fold{k}"/"compact.json.gz" if trained else filename(results, tag, k)
        g = Compact(name, tag, k).g
        mix.append([1.-g, g])
    receipts = pd.read_csv(results/"rays"/"15"/scale/(tag+"_ledger.csv"))
    selected = receipts[receipts.method == "proposal"]
    verify_reference(points, refs["P58"], y, np.ones(len(y)), CUTOFF[tag], selected)
    return points, refs["P58"], y, fold, np.ones(len(y)), ctx["ev"], np.array(mix)


def transfer_data(root, results, study, period, region, k):
    data = root/PERIODS[period]/region
    stem = f"{period}_{region}_fold{k}"
    sig = signature(data)
    index = pd.read_csv(results/(period+"_inputs.csv"))
    if set(index.loc[index.region == region, "sha256"]) != {sig}:
        raise ValueError("Unrecognized California inputs")
    net = root/"verified"/".cache"
    _, digest = info(net, load_base(study, net, k, False), k, False)
    bank = verify_npz(data/"chronological", stem+"_values", sig, digest)
    with np.load(data/"meta.npz") as z:
        y, w, event = z["mag"].astype(float), z["weight"].astype(float), z["event"]
    points = {key: bank[key].astype(float) for key in (*FAMILIES, *POST, *POSITIVE)}
    g = Compact(filename(results/"verified", TAG, k), TAG, k).g
    table = pd.read_csv(results/period/"verified"/(stem+"_comparison.csv"))
    mask = ((table.population == "all") & (table.method == "P58")
            & (table.reference == "mix") & (table.threshold == 5))
    selected = table[mask].rename(columns=dict(all_d="d_MAE", high_d="d_tail",
                                               all_mae="MAE", high_mae="tail_MAE"))
    verify_reference(points, bank["P58"], y, w, 5., selected)
    return points, bank["P58"], y, np.full(len(y), k), w, event, np.array([[1.-g, g]])


def menu(table, scope):
    if scope == "records":
        yield "common", TRIO, False, False
        yield "folds", TRIO, True, False
        yield "contains", POSITIVE, True, False
    yield "shift", TRIO, True, True
    if scope != "events":
        yield "post", POST, True, True
        if all(key in table for key in FAMILIES):
            yield "all_heads", FAMILIES, True, True
        if "ordinary" in table and "free15" in table:
            yield "extra", (*FAMILIES, "ordinary", "free15"), True, True


def compare(a, q, y, w, group, offset, initial, names, facts):
    """Return the bracket and the mixtures and supports needed to check it."""
    fit = solve(a, y, q, w, group, offset, initial=initial)
    ids, index = np.unique(group, return_inverse=True)
    mix = fit.blend[index]
    value = (a*mix[:, :-1]).sum(axis=1)+mix[:, -1]
    delta = (w*(abs(value-y)-abs(q-y))[:, None]).sum(axis=0)
    np.testing.assert_allclose(delta, fit.deltas, rtol=1.e-9, atol=1.e-10)
    np.testing.assert_allclose(fit.blend[:, :-1].sum(axis=1), 1.)
    if np.any(fit.blend[:, :-1] < 0.) or (not offset and np.any(fit.blend[:, -1] != 0.)):
        raise AssertionError("Invalid upper blend")
    if initial is not None:
        pred = (a*initial[index]).sum(axis=1)
        np.testing.assert_allclose(pred, q, atol=1.e-12, rtol=1.e-12)
        if fit.lower > 1.e-8 or fit.upper > 1.e-8:
            raise AssertionError("Positive control failed")
    line = dict(**facts, columns=" ".join(names), lower=fit.lower, upper=fit.upper,
                first=delta[0], high=delta[1], iterations=fit.iterations,
                resolved=fit.upper-fit.lower <= fit.tolerance, status=fit.status,
                first_price=fit.price[0], high_price=fit.price[1])
    solutions, witnesses = [], []
    names = (*names, "intercept")
    for ix, label in enumerate(ids):
        row = dict(**facts, stratum=label)
        row.update(dict(zip(names, fit.blend[ix])))
        solutions.append(row)
    for i, j, probability, theta, gradient in fit.supports:
        witnesses.append(dict(**facts, stratum=ids[i], population=j, mass=probability,
                              theta=" ".join(map(repr, theta.tolist())),
                              support=" ".join(map(repr, gradient.tolist()))))
    return line, solutions, witnesses


def evaluate(inputs, tag, scale, t, prefix, dest):
    bank, target, y, fold, weight, event, truth = inputs
    start = monotonic()
    rows, solutions, atoms, internal = [], [], [], []
    for j, d in enumerate(DURATIONS):
        q = target[:, j]
        base = dict(catalogue=tag, scale=scale, seconds=d)
        for scope in ("records", "low", "events"):
            w = populations(y, t, weight, low=scope == "low", events=event if scope == "events" else None)
            raw = np.stack([bank[key][:, j] for key in TRIO], axis=1)
            oracle = np.clip(y, raw.min(axis=1), raw.max(axis=1))
            delta = (w*(abs(oracle-y)-abs(q-y))[:, None]).sum(axis=0)
            internal.append(dict(**base, scope=scope, first=delta[0], high=delta[1]))
            for family, keys, separate, offset in menu(bank, scope):
                x = np.stack([bank[key][:, j] for key in keys], axis=1)
                parts = fold if separate else np.zeros_like(fold)
                result, blends, supports = compare(x, q, y, w, parts, offset,
                    truth if family == "contains" else None, keys, dict(**base, scope=scope, family=family))
                rows.append(result)
                solutions.extend(blends)
                atoms.extend(supports)
            print(prefix, d, scope, round(monotonic()-start, 1), flush=True)
    dest.mkdir(exist_ok=True, parents=True)
    for key, records in (("frontier", rows), ("blends", solutions),
                         ("certificate", atoms), ("internal", internal)):
        pd.DataFrame(records).to_csv(dest/(prefix+"_"+key+".csv"), index=False, float_format="%.17g")


def main(a):
    if a.scale in PERIODS:
        if a.tags or a.study is None:
            raise ValueError("Temporal study uses both regions and requires the original code directory")
        for k in a.folds:
            for region in ("nc", "sc"):
                inp = transfer_data(a.root, a.results, a.study, a.scale, region, k)
                evaluate(inp, TAG, a.scale, 5., f"{region}_fold{k}", a.results/"oracles"/a.scale)
    else:
        for tag in a.tags or list(THRESHOLDS):
            inp = source_data(a.root, a.results, tag, a.scale)
            evaluate(inp, tag, a.scale, CUTOFF[tag], tag, a.results/"oracles"/a.scale)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--study", type=Path)
    p.add_argument("--scale", choices=("archive", "pilot", "full", *PERIODS), required=True)
    p.add_argument("--folds", type=int, nargs="+", choices=range(5), default=[0])
    p.add_argument("--tags", nargs="+", choices=(*THRESHOLDS, TAG))
    with threadpool_limits(1):
        main(p.parse_args())
