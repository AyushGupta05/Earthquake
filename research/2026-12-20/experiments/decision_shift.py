"""Produce chronological and shuffled predictions. This program does not score them."""
from __future__ import annotations

import argparse
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments import decision_controls as controls, decision_data as data
from experiments import decision_forests as forest, decision_risk as risk, decision_store as store
from experiments import distance_evaluation as evaluation, distance_score as ds
from experiments import grid_projection as gp, mean_inputs as mi, mean_stack as ms
from experiments import refit_grid, shortfall_replay, signs, tree_reference as tr


def split(items, n):
    return {k:v[:n] for k, v in items.items()}, {k:v[n:] for k, v in items.items()}


def projected(prob, ref, pool, y, t, w, groups):
    """The P250 point rule on the original 0 to 10 scale."""
    def panel(sl):
        f = forest.bins(prob[sl])
        return f, ref[sl], pool[sl], {"P15":signs.features(f, ref[sl], t)[0]}
    f, r, p, x = panel(slice(0, len(y)))
    fit = gp.fit(f, r, p, y, t, w, groups, x)
    f, r, p, x = panel(slice(len(y), None))
    reports = fit.apply(f, r, p, x)
    change = refit_grid.infer(fit.tree, x["P15"])
    _, q = shortfall_replay.menu(f, r, p, t, change, "plain")
    out = dict(P248=reports[gp.PRIMARY], quarter=reports[gp.CHECK],
               unprojected=reports["P248_plain"], ordinary=q[:, 2])
    diagnostics = next(a for a in fit.checks if a["method"] == gp.PRIMARY)
    return out, dict(**diagnostics, grid=fit.scale)


def scored(train, held, cal, test, y, t, w, groups):
    """Translated point regressions, four tagged scores and original P274 selection."""
    c, h = ms.controls(train, held, y, w, groups, t)
    c, h = {**cal, **c}, {**test, **h}
    plans, logs = ms.select(c, y, t, w, {"P268":.5})
    out = dict(P268=plans["P268"].issue(h), anchor=h["anchor"], up16=h["up16"])
    grid = ds.Grid(t)
    target = np.clip(y, grid.nodes[0], grid.nodes[-1])
    np.testing.assert_array_equal(target >= t, y >= t)
    for mode in controls.SCORES:
        mass, fit = ds.holdout(grid, mode, train, target, w, groups, 274000)
        valid = grid.nodes[grid.decisions(mass)]
        act = grid.nodes[grid.decisions(ds.predict(grid, fit, held))]
        name = evaluation.name(mode)
        options, rows = evaluation.select(mode, c, valid, y, t, w)
        out[name] = evaluation.issued(mode, options, h, act)[name]
        logs.append(rows[0])
    return out, logs, np.count_nonzero(target != y)


def exact_restore(scale, v, translated, native):
    """Pure references retain their exact values through an affine round trip."""
    for k, point in translated.items():
        if np.array_equal(v, point):
            return native[k]
    return scale.restore(v)


def construct(fit_x, fit_y, cal_x, cal_y, held_x, group, cutoff):
    """Outcomes for the test role are neither arguments nor read by this function."""
    n = len(cal_y)
    query = np.vstack([cal_x, held_x])
    w = np.ones(n)
    scale = forest.Scale.from_fit(fit_y, cutoff)
    normalized = scale.units(cal_y)
    translated = scale.shift(normalized)
    for y, t in ((normalized, scale.cut), (translated, scale.shifted)):
        np.testing.assert_array_equal(y >= t, cal_y >= cutoff)
    prob, leaf = forest.banks(fit_x, fit_y, query)
    f = forest.bins(prob[0])
    mix = forest.bins(prob[1]).quantile(.5)
    pool = f.quantile(.5)
    a, diagnostic = projected(prob[0], mix, pool, normalized, scale.cut, w, group)
    ordinary = {"pool":pool, "mix":mix}
    for mode in tr.MODELS:
        model = tr.fit(fit_x, scale.units(fit_y), mode)
        ordinary[mode] = model.predict(query)
    shift = {k:scale.shift(v) for k, v in ordinary.items()}
    features = forest.features(prob, scale)
    shifted_cal, shifted_test = split(shift, n)
    train = mi.design(features[:n], shifted_cal)
    held = mi.design(features[n:], shifted_test)
    b, decisions, clipped = scored(train, held, shifted_cal, shifted_test, translated,
                                    scale.shifted, w, group)
    extra = risk.tilts(f, scale.cut)
    cal, test = split({k:scale.native(v) for k, v in {**ordinary, **extra}.items()}, n)
    def original(design, named):
        midpoint = .5*(named["pool"]+named["plain"])
        np.testing.assert_allclose(scale.restore(design[0]), midpoint, atol=2.e-9, rtol=1.e-12)
        return midpoint, design[1]
    panel = controls.Panel(fit_x, fit_y, cal_x, cal_y, held_x, w, group, cutoff,
                           original(train, cal), original(held, test), cal, test)
    panel.validate()
    out = {k:test[k] for k in mi.REPORTS}
    out.update({k:scale.native(v) for k, v in a.items()})
    translated_refs = {**shifted_test, "anchor":held[0]}
    originals = {**out, "anchor":panel.held[0]}
    out.update({k:exact_restore(scale, v, translated_refs, originals) for k, v in b.items()})
    if set(out) != set(controls.POINTS):
        raise ValueError("Missing point method")
    info = dict(projection=diagnostic, selection=decisions, clipped=clipped,
                scale=dict(low=scale.low, step=scale.step, cut=scale.cut, translated=scale.shifted))
    return panel, dict(**out, leafMedian=leaf[n:]), info


def inputs(table):
    f, c, t = table.fit, table.cal, table.test
    return (table.x[f], table.y[f], table.x[c], table.y[c], table.x[t],
            table.groups[c], table.threshold)


def run(stage, tag):
    if stage == "shuffle":
        store.seal("time")
    start = monotonic()
    table = data.load(tag, stage)
    ident = table.pins()
    rows = table.source_rows[table.test]
    if store.locations(stage, tag)[1].is_file():
        store.manifest(stage, tag, rows, ident)
        print(stage, tag, "existing file verified", flush=True)
        return
    panel, points, logs = construct(*inputs(table))
    print(stage, tag, "both candidates", round(monotonic()-start, 1), flush=True)
    extra, info = controls.fit(panel)
    store.record(stage, tag, rows, {**points, **extra}, ident, {**logs, **info})
    print(stage, tag, "all predictions recorded", round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=data.STAGES)
    parser.add_argument("tasks", nargs="*", help="Omit for all four tasks")
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    if not set(args.tasks).issubset(data.SOURCES):
        parser.error("Unexpected task")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for task in args.tasks or data.SOURCES:
            run(args.stage, task)
        if args.seal:
            store.seal(args.stage, create=True)
            print(args.stage, "complete", flush=True)
