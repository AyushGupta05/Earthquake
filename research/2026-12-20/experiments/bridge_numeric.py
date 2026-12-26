"""P220. Test separate calibration of the move to the ordinary median."""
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
from experiments.midpoint import Law, recover
from experiments.cycle_policy import PREVIOUS, SOURCES, DIRECT, MODEL, SHARED, learn
from experiments import rank_response as previous
from experiments.median_bridge import PRIMARY, METHODS, fit
from experiments.cycle_numeric import movement
from experiments.switch_numeric import differences
from experiments.predictable_gains import Design
from experiments import ctr_sources, ctr_eval
from experiments.ctr_transfer import same
from experiments.projection import UniformBins
from experiments.edge_numeric import aggregate


NEW = set(METHODS)
REPEAT = (previous.PRIMARY, previous.CENTER, previous.FULL)
CONTROL = {PREVIOUS:PREVIOUS, DIRECT:DIRECT, MODEL:"posterior"}
CHECK = set(CONTROL.values()) | set(base.FIXED) | {SHARED, *REPEAT}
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
    test_hist,predict = menu(test)
    for budget,rep,i in samples:
        sel = cal[i]
        seq = group[sel]
        count = np.unique(seq).size
        gains,state = base.estimates(yy[sel],seq,q[i],width[i],t,post[i])
        w = np.ones(len(sel))
        hist = UniformBins(prob[1][sel,::sign], lower=-.05)
        fraction, table, _ = recover(hist, q[i], yy[sel], t, seq, w,
                                      seed=[154, seed, fold, count, rep], design=design.part(i))
        for key, ref in ((DIRECT, DIRECT), (MODEL, "posterior")):
            np.testing.assert_allclose(table[key], gains[ref], rtol=1.e-9, atol=1.e-10)
            table[key] = gains[ref]
        rule = learn(Law(hist, q[i], yy[sel], t, w, fraction), table)
        rank = fit(hist, t, q[i, 0], w, yy[sel], seq)
        actions = rank.apply(test_hist, predict[:, 0])
        past = previous.fit(hist, t, q[i, 0], w, yy[sel], seq).apply(test_hist, predict[:, 0])
        actions.update({k:past[k] for k in REPEAT})
        if set(actions) != NEW | set(REPEAT):
            raise ValueError("Unexpected comparisons")
        info = dict(cut=cut, direction="high" if sign>0 else "low", budget=budget,
                    replicate=rep, n=len(test), n_high=high[test].sum(),
                    cal=len(sel), cal_groups=count, cal_high=high[sel].sum(),
                    ordinary=state["ordinary"], high=state["high"], single=state["single"])
        rows = measure(rule, yy[test], high[test], predict, actions)
        yield [dict(**info, **row) for row in rows], [dict(**info, **note) for note in rank.logs]


def measure(rule, y, high, q, extra):
    """Task errors use the training range as their unit. No label enters issuance."""
    actions = {name:z for name,z in rule.issue(q).items() if name in (*CONTROL, SHARED)}
    actions.update(extra)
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
    n = len(NEW)+len(CHECK)
    counts = z.groupby(["budget","method","seed","cut","direction"])
    if (len(counts)!=3*n*2*2*2 or len(z)!=n*17*2*2*2*5
            or any(len(v)!=5*(1 if k[0]=="full" else 8)
                   or v.n.sum()!=row.rows*(1 if k[0]=="full" else 8)
                   for k,v in counts)):
        raise ValueError("Unbalanced task evaluation")
    return z,pd.DataFrame(logs)


def reconcile(frame, study):
    folder = Path("results")/"rank_numeric"/study
    prior = pd.concat((pd.read_csv(p, dtype={"budget":str}, float_precision="round_trip")
                       for p in sorted(folder.glob("tasks_*.csv"))), ignore_index=True)
    if set(frame.method) & set(prior.method) != CHECK:
        raise ValueError("Unexpected historical controls")
    same(frame.drop(columns="changed"), prior.drop(columns="changed"), CHECK)


def bounds(info):
    records = []
    for label, g in (("all", info), ("absent", info[info.cal_high == 0])):
        for (cut, size, name), a in g.groupby(["cut", "budget", "method"]):
            line = dict(cut=cut, budget=size, method=name, calibration=label, count=len(a),
                        max_violation=a.violation.max(),
                        support_pass=((a.lower >= 0.) & (a.lower_high > 0.)).sum(),
                        transfer_pass=((a.inductive >= 0.) & (a.inductive_high > 0.)).sum())
            for item in ("lower", "lower_high", "inductive", "inductive_high", "moved",
                         "offset_low", "offset_high", "direct", "direct_high", "segments",
                         "switches", "conflict_low", "conflict_high"):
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
    files.extend(Path(__file__).with_name(name+".cpp") for name in ("midpoint_scan", "cycle_mean", "interval_scan"))
    for name in ("bridge_numeric", "median_bridge", "universal_rank", "universal_path",
                 "rank_games", "rank_physical", "rank_response", "frontier",
                 "coarse_policy", "interval_transfer", "strata", "strata_solver", "strata_policy", "cycle_numeric", "cycle_policy",
                 "midpoint", "pair_cycles",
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
    reconcile(data, study)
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
    parser.add_argument("--dest", type=Path, default=Path("results/bridge_numeric"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/bridge_numeric"))
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    default = ctr_sources.ROOT if args.study == "ctr" else Path(".cache/ird")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        evaluate(args.study, args.root or default, args.dest/args.study, args.cache/args.study,
                 args.offset, args.stride, args.reuse)
