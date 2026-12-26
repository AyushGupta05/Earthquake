"""P194. Change only the decision rule on both fixed regression panels."""
import argparse
import hashlib
from types import SimpleNamespace
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from experiments import exchange_numeric as base
from experiments.frontier import wmed
from experiments.ird_fit import selected,signature
from experiments.ird_split import indices, read, split, REPEATS, NAMES
from experiments.lattice_rule import RATIOS
from experiments.strata_policy import (
    PRIMARY, PREVIOUS, SOURCES, DIRECT, MODEL, CONFIGS, DIAGNOSTICS, learn)
from experiments.switch_numeric import differences, historical
from experiments.predictable_gains import Design
from experiments import ctr_sources, ctr_eval
from experiments.ctr_transfer import same
from experiments.projection import UniformBins
from experiments.edge_numeric import aggregate


CONTROL = {PREVIOUS:PREVIOUS, DIRECT:DIRECT, MODEL:"posterior"}
CHECK = set(CONTROL.values()) | set(base.FIXED)
PROGRAM = SimpleNamespace(primary=PRIMARY)


def trial(prob,sign,cut,y,train,cal,test,group,samples,seed,fold):
    oriented = sign*y
    lo,hi = oriented[train].min(),oriented[train].max()
    cutoff = np.quantile(oriented[train],cut)
    scale = (hi-lo)/10.
    t,yy = (cutoff-lo)/scale,(oriented-lo)/scale
    high = oriented>=cutoff
    if np.any(high!=(yy>=t)):
        raise ArithmeticError("Transformed cutoff broke a tie")

    def menu(idx):
        f = UniformBins(prob[1][idx,::sign],lower=-.05)
        r,h = [UniformBins(prob[i][idx,::sign],lower=-.05).quantile(.5) for i in (0,2)]
        p = f.quantile(.5)
        return f,np.column_stack((r,p,h,(p+h)*.5,wmed(f,t,RATIOS)))

    f,q = menu(cal)
    width = ((f.quantile(.9)-f.quantile(.1))/2.563).clip(.04,1.25)
    design = Design.from_bins(f,q,yy[cal],t)
    post = design.expected
    _,predict = menu(test)
    for budget,rep,i in samples:
        sel = cal[i]
        seq = group[sel]
        count = np.unique(seq).size
        gains,state = base.estimates(yy[sel],seq,q[i],width[i],t,post[i])
        draw,_ = design.part(i).apply(q[i], yy[sel], t, seq, np.ones(len(sel)),
                                      [154, seed, fold, count, rep])
        for key, ref in (("direct", DIRECT), ("model", "posterior")):
            np.testing.assert_allclose(draw[key], gains[ref], rtol=1.e-9, atol=1.e-10)
        table = {PREVIOUS:draw["main"], DIRECT:gains[DIRECT], MODEL:gains["posterior"]}
        rule = learn(q[i], t, np.ones(len(sel)), table)
        info = dict(cut=cut, direction="high" if sign>0 else "low", budget=budget,
                    replicate=rep, n=len(test), n_high=high[test].sum(),
                    cal=len(sel), cal_groups=count, cal_high=high[sel].sum(),
                    ordinary=state["ordinary"], high=state["high"], single=state["single"])
        rows = measure(rule, yy[test], high[test], predict)
        yield [dict(**info, **row) for row in rows], [dict(**info, **v) for v in diagnostics(rule)]


def measure(rule, y, high, q):
    """Task errors use the training range as their unit. No label enters issuance."""
    actions = rule.issue(q)
    actions.update({k:q[:, j] for j, k in enumerate(base.FIXED)})
    truth = base.observed(y, high, q)
    for name, val in actions.items():
        movement = (actions[PRIMARY]-val)/10.
        delta = np.abs(actions[PRIMARY]-val) > 1.e-9
        loss = np.abs(y-val)/10.
        mse = pair = (np.nan, np.nan)
        if name in SOURCES:
            error = (rule.scores[name]-truth)/10.
            mse = np.mean(error[:, 1:]**2, axis=1)
            pair = 2.*np.var(error, axis=1)
        yield dict(method=CONTROL.get(name, name), loss=loss.sum(), tail=loss[high].sum(),
                   mse=mse[0], mse_high=mse[1], pairs=pair[0], pairs_high=pair[1],
                   changed=float(delta.any()), amount=movement.mean(), absolute=np.abs(movement).mean(),
                   fraction=delta.mean())


def diagnostics(rule):
    for name, run in rule.searches.items():
        z = run.result
        key = CONFIGS[name][0]
        i, j, rate = rule.plans[key]
        g = rule.scores[key]
        a, b = ((1.-rate)*g[:, max(0, i)]+rate*g[:, max(0, j)])/run.scales
        old = (a*a*b)**(1./3.) if min(a, b) > 0. else 0.
        yield dict(method=name, steps=run.iterations, stopped=run.reason in ("limit", "stalled"),
                   gap=run.gap, original=old, lower=run.lower, upper=run.upper,
                   improved=run.lower > old+1.e-10, moved=not z.incumbent, distance=z.distance,
                   high_cost=(1.-z.share)*z.distance, low_support=(z.lotteries[0] > 1.e-8).sum())


def run(row,root):
    frame = read(root,row.dataset)
    x,y = frame.iloc[:,1:].to_numpy("f4"),frame.iloc[:,0].to_numpy(float)
    scores,logs = [],[]
    for seed in REPEATS:
        folds,group = split(x,seed)
        for j in range(5):
            tr,va,te = indices(folds,j)
            path = root/"forecasts"/row.dataset/f"r{seed}_f{j}.npz"
            with np.load(path) as z:
                if (z["digest"].item()!=signature(x,y,tr,va,te,seed,j)
                        or float(z["low"])!=y[tr].min() or float(z["high"])!=y[tr].max()):
                    raise ValueError("Incompatible forecast input")
                prob = [z[k] for k in base.FIXED]
                if any(a.shape!=(len(x),101) for a in prob):
                    raise ValueError("Wrong forest grid")
            meta = dict(dataset=row.dataset,family=row.family,seed=seed,fold=j)
            samples = list(base.panels(group[va],seed,j))
            for sign in (1,-1):
                for cut in base.TARGETS:
                    for a,b in trial(prob,sign,cut,y,tr,va,te,group,samples,seed,j):
                        scores.extend({**meta,**item} for item in a)
                        logs.extend({**meta,**item} for item in b)
    z = pd.DataFrame(scores)
    n = len(CONFIGS)+len(DIAGNOSTICS)+len(CHECK)
    counts = z.groupby(["budget","method","seed","cut","direction"])
    if (len(counts)!=3*n*2*2*2 or len(z)!=n*17*2*2*2*5
            or any(len(v)!=5*(1 if k[0]=="full" else 8)
                   or v.n.sum()!=row.rows*(1 if k[0]=="full" else 8)
                   for k,v in counts)):
        raise ValueError("Unbalanced task evaluation")
    return z,pd.DataFrame(logs)


def reconcile(frame, previous):
    """Earlier group means were stored with 12 significant digits."""
    if set(frame.method) & set(previous.method) != CHECK:
        raise ValueError("Old and new decisions were not separated")
    prior = previous[previous.method.isin(CHECK)].copy()
    total = prior.cal_groups*prior.draws
    if not np.isfinite(total).all() or (prior.draws <= 0).any():
        raise ValueError("Invalid archived group counts")
    groups = total.round()/prior.draws
    np.testing.assert_allclose(groups, prior.cal_groups, rtol=5.1e-12, atol=0.)
    same(frame.drop(columns="changed"), prior.assign(cal_groups=groups), CHECK)


def movement(frame):
    keys = base.TASK+["cut", "budget", "method"]
    out = []
    for label, g in (("all", frame), ("absent", frame[frame.cal_high == 0])):
        x = g.groupby(keys)[["changed", "fraction", "amount", "absolute"]].mean().reset_index()
        out.append(x.assign(calibration=label))
    return pd.concat(out, ignore_index=True)


def bounds(info):
    records = []
    for label, g in (("all", info), ("absent", info[info.cal_high == 0])):
        for (cut, size, name), a in g.groupby(["cut", "budget", "method"]):
            line = dict(cut=cut, budget=size, method=name, calibration=label, count=len(a),
                        max_gap=a.gap.max(), steps_max=a.steps.max(), stops=a.stopped.sum())
            for item in ("steps", "gap", "original", "lower", "upper", "improved", "moved",
                         "distance", "high_cost", "low_support"):
                line[item] = a[item].mean()
            records.append(line)
    return pd.DataFrame(records)


def deletion(primary):
    rows = []
    for metric in ("mae", "tail_mae"):
        x = primary.pivot(index=base.TASK, columns="method", values=metric)
        if not (x.groupby(level="dataset").size() == 2).all() or not np.isfinite(x).all().all():
            raise ValueError("An orientation is missing")
        diff = x.rsub(x[PRIMARY], axis=0)
        for method, group in diff.groupby(level="dataset").mean().items():
            omitted = (group.sum()-group)/(len(group)-1)
            for item, val in group.items():
                rows.append(dict(metric=metric, reference=method, dataset=item, mean=group.mean(),
                                 difference=val, without=omitted[item]))
    return pd.DataFrame(rows)


def fingerprint(row, root):
    h = hashlib.sha256()
    h.update(str((row.dataset, row.family, row.rows)).encode())
    files = [root/(NAMES.get(row.dataset, row.dataset)+".csv")]
    files.extend(root/"forecasts"/row.dataset/f"r{seed}_f{j}.npz" for seed in REPEATS for j in range(5))
    for name in ("strata", "strata_solver", "strata_policy", "strata_numeric",
                 "predictable_gains", "predictable", "exchange_numeric", "exchange_risk",
                 "ird_fit", "ird_split", "lattice_rule", "projection", "ordered_pool", "landmark"):
        files.append(Path(__file__).with_name(name+".py"))
    for path in files:
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def cached(row, root, cache, reuse):
    """Persist completed task metrics separately. A partial task cannot be resumed."""
    local = cache/row.dataset
    stamp = local/"digest"
    names = ("scores", "checks", "movement")
    paths = [local/(name+".parquet") for name in names]
    value = fingerprint(row, root)
    if reuse and stamp.is_file() and stamp.read_text() == value and all(p.is_file() for p in paths):
        return [pd.read_parquet(p) for p in paths]
    frame, info = run(row, root)
    parts = [aggregate(frame), info, movement(frame)]
    local.mkdir(exist_ok=True, parents=True)
    stamp.write_text("")
    for path, data in zip(paths, parts):
        data.to_parquet(path, index=False)
    stamp.write_text(value)
    return parts


def evaluate(study, root, dest, cache, offset=0, stride=1, reuse=False):
    tasks = list(ctr_sources.roster(root) if study == "ctr" else selected(root))
    if len(tasks) != (25 if study=="ctr" else 28) or not 0 <= offset < stride <= len(tasks):
        raise ValueError("Unexpected roster or shard")
    t0 = monotonic()
    buf, checks, moves = [], [], []
    for row in tasks[offset::stride]:
        frame, info, shift = cached(row, root, cache, reuse)
        buf.append(frame)
        checks.append(info)
        moves.append(shift)
        print(row.dataset, len(frame), round(monotonic()-t0, 2), flush=True)
    if stride != 1:
        return
    data = pd.concat(buf, ignore_index=True)
    primary = ctr_eval.validate(data, tasks)
    reconcile(data, historical(study, root))
    dest.mkdir(parents=True, exist_ok=True)

    def save(name, frame):
        frame.to_csv(dest/(name+".csv"), index=False, float_format="%.16g")

    save("deletion", deletion(primary))
    save("diagnostics", bounds(pd.concat(checks, ignore_index=True)))
    save("contrasts", differences(data, PROGRAM))
    means = ctr_eval.summarize(data).query("subset == 'all'")
    move = pd.concat(moves, ignore_index=True)
    keys = base.CONDITIONS+["method"]
    save("means", means.merge(move.groupby(keys)[
        ["changed","fraction","amount","absolute"]].mean().reset_index(),
        on=keys, validate="1:1"))
    for (cut, size, side), block in data.groupby(["cut","budget","direction"]):
        save(f"tasks_{round(cut*100)}_{size}_{side}", block)
    print("matched", data.method.isin(CHECK).sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("ctr", "ird"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("results/strata_numeric"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/strata_numeric"))
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    default = ctr_sources.ROOT if args.study == "ctr" else Path(".cache/ird")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        evaluate(args.study, args.root or default, args.dest/args.study, args.cache/args.study,
                 args.offset, args.stride, args.reuse)
