"""P184 and P188. Evidence thresholds in the two fixed regression studies."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from experiments import exchange_numeric as base
from experiments.frontier import wmed
from experiments.ird_fit import selected,signature
from experiments.ird_split import indices, read, split, REPEATS
from experiments.lattice_rule import RATIOS
from experiments.switch_policy import PROGRAMS, ORIGINAL
from experiments import ctr_sources, ctr_eval
from experiments.ctr_transfer import same
from experiments.leave_numeric import diagnostics
from experiments.projection import UniformBins
from experiments.edge_numeric import aggregate

PRIMARY = 'P184'
CHECK = {'P145', 'P145_crossed', 'P145_half', 'P145_single', 'P145_observed',
         'reference', 'pool', 'homogeneous', 'posterior', 'P153', 'P153_quarter',
         'P153_constant', 'P172', 'P177_product', 'P177', 'P177_quarter', 'P177_half'}


def trial(prob,sign,cut,y,train,cal,test,group,samples,seed,fold,program=ORIGINAL):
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
    design = program.design.from_bins(f,q,yy[cal],t)
    post = design.prior.expected
    _,predict = menu(test)
    for budget,rep,i in samples:
        sel = cal[i]
        seq = group[sel]
        count = np.unique(seq).size
        gains,state = base.estimates(yy[sel],seq,q[i],width[i],t,post[i])
        draw,report = design.part(i).apply(q[i],yy[sel],t,seq,np.ones(len(sel)),
                                          [154,seed,fold,count,rep])
        for key,ref in (("direct","P145_observed"),("model","posterior")):
            np.testing.assert_allclose(draw.pop(key),gains[ref],rtol=1.e-9,atol=1.e-10)
        extra = draw
        info = dict(cut=cut,direction="high" if sign>0 else "low",budget=budget,
                    replicate=rep,n=len(test),n_high=high[test].sum(),
                    cal=len(sel),cal_groups=count,cal_high=high[sel].sum(),
                    ordinary=state["ordinary"],high=state["high"],single=state["single"])
        results = list(measure({**gains,**extra},yy[test],high[test],predict,program))
        yield [dict(**info,**row) for row in results],[dict(**info,**v) for v in report]


def measure(est,y,high,q,program=ORIGINAL):
    """Ordered-pair MSE includes the diagonal. Check decisions in prediction space."""
    truth = base.observed(y,high,q)
    primary = base.readout(q,q[:,0],base.select(est[program.primary]))
    for item in base.assess(est,y,high,q):
        name = item["method"]
        pair = (np.nan,np.nan)
        if name in est:
            pair = 2.*np.var((est[name]-truth)/10.,axis=1)
            other = base.readout(q,q[:,0],base.select(est[name]))
        else:
            other = q[:,base.FIXED.index(name)]
        movement = (primary-other)/10.
        yield dict(**item,pairs=pair[0],pairs_high=pair[1],
                   changed=float(np.any(np.abs(primary-other)>1.e-9)),
                   amount=movement.mean(),absolute=np.abs(movement).mean(),
                   fraction=np.mean(np.abs(primary-other)>1.e-9))


def run(row,root,program=ORIGINAL):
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
                    for a,b in trial(prob,sign,cut,y,tr,va,te,group,samples,seed,j,program):
                        scores.extend({**meta,**item} for item in a)
                        logs.extend({**meta,**item} for item in b)
    z = pd.DataFrame(scores)
    n = 9+len(program.methods)-2
    counts = z.groupby(["budget","method","seed","cut","direction"])
    if (len(counts)!=3*n*2*2*2 or len(z)!=n*17*2*2*2*5
            or any(len(v)!=5*(1 if k[0]=="full" else 8)
                   or v.n.sum()!=row.rows*(1 if k[0]=="full" else 8)
                   for k,v in counts)):
        raise ValueError("Unbalanced task evaluation")
    return z,pd.DataFrame(logs)


def historical(study, root):
    if study == "ctr":
        earlier = pd.read_parquet(root/"pair.parquet")
        constant = earlier[earlier.method == "P153_constant"]
        return pd.concat([pd.read_parquet(root/"without.parquet"), constant], ignore_index=True)
    rows = []
    for cut in (95, 99):
        for size in ("32", "128", "full"):
            path = f"tasks_{cut}_{size}.csv"
            items = []
            for experiment in ("leave_numeric", "edge_numeric"):
                data = pd.read_csv(Path("results")/experiment/path, dtype={"budget":str})
                if experiment == "edge_numeric":
                    data = data[data.method == "P153_constant"]
                items.append(data.drop(columns="changed"))
            rows.extend(items)
    return pd.concat(rows, ignore_index=True)


def aligned(frame, prev):
    if set(prev.method) & set(frame.method) != CHECK:
        raise ValueError("Missing or extra controls")
    # Stored CSV group means used 12 significant digits. The number of groups
    # summed over all draws is an integer. Recover it before comparing means.
    total = prev.cal_groups*prev.draws
    if not np.isfinite(total).all() or (prev.draws <= 0).any():
        raise ValueError("Invalid archived group counts")
    groups = total.round()/prev.draws
    np.testing.assert_allclose(groups, prev.cal_groups, rtol=5.1e-12, atol=0.)
    same(frame.drop(columns="changed"), prev.assign(cal_groups=groups), CHECK)


def differences(data, program=ORIGINAL):
    """Head-to-head decisions, and net differences with both directions required."""
    out = []
    for key, block in data.groupby(base.CONDITIONS):
        p = block[block.method == program.primary].set_index(base.TASK).sort_index()
        for name, g in block.groupby("method"):
            b = g.set_index(base.TASK).sort_index()
            pd.testing.assert_index_equal(p.index, b.index)
            valid = p.tail_mae.notna() & b.tail_mae.notna()
            win = (p.mae <= b.mae) & (p.tail_mae < b.tail_mae)
            loss = (p.mae >= b.mae) & (p.tail_mae > b.tail_mae)
            tie = (p.mae == b.mae) & (p.tail_mae == b.tail_mae)
            row = dict(**dict(zip(base.CONDITIONS, key)), reference=name, valid=valid.sum(),
                       wins=win.sum(), losses=loss.sum(), ties=tie.sum(),
                       other=(valid & ~(win | loss | tie)).sum())
            for metric in ctr_eval.METRICS:
                delta = p[metric]-b[metric]
                row[metric+"_delta"] = delta.mean()
                row[metric+"_better"] = (delta < 0.).sum()
                row[metric+"_worse"] = (delta > 0.).sum()
                row[metric+"_family"] = delta.groupby(level="family").mean().mean()
            out.append(row)
    return pd.DataFrame(out)


def deletion(primary, program=ORIGINAL):
    rows = []
    for metric in ("pairs_high", "mae", "tail_mae"):
        x = primary.pivot(index=base.TASK, columns="method", values=metric)
        if not (x.groupby(level="dataset").size() == 2).all():
            raise ValueError("An orientation is missing")
        diff = x.drop(columns=list(base.FIXED)).rsub(x[program.primary], axis=0)
        if not np.isfinite(diff.to_numpy()).all():
            raise ValueError("Incomplete primary comparisons")
        for method, group in diff.groupby(level="dataset").mean().items():
            omitted = (group.sum()-group)/(len(group)-1)
            for item, val in group.items():
                rows.append(dict(metric=metric, reference=method, dataset=item, mean=group.mean(),
                                 difference=val, without=omitted[item]))
    return pd.DataFrame(rows)


def previous_scores(study, data, program):
    """P188 reuses P184 gains. Only the primary for the movement column changes."""
    for past in program.previous:
        root = Path("results")/(past.folder+"_numeric")/study
        rows = []
        for cut in (95, 99):
            for size in ("32", "128", "full"):
                for side in ("high", "low"):
                    path = root/f"tasks_{cut}_{size}_{side}.csv"
                    rows.append(pd.read_csv(path, dtype={"budget":str}))
        frame = pd.concat(rows, ignore_index=True)
        common = (set(past.methods) & set(program.methods))-CHECK-{"direct","model"}
        if (set(frame.method) & set(data.method)) != common or not common:
            raise ValueError("Changed product controls")
        same(data.drop(columns="changed"), frame.drop(columns="changed"), common)


def evaluate(study, root, dest, program=ORIGINAL):
    tasks = ctr_sources.roster(root) if study == "ctr" else selected(root)
    if len(tasks) != (25 if study == "ctr" else 28):
        raise ValueError("Unexpected roster")
    t0 = monotonic()
    buf, checks, moves = [], [], []
    for row in tasks:
        frame, info = run(row, root, program)
        buf.append(aggregate(frame))
        checks.append(info)
        for label, g in (("all", frame), ("absent", frame[frame.cal_high == 0])):
            move = g.groupby(base.TASK+["cut","budget","method"])[
                ["changed","fraction","amount","absolute"]].mean().reset_index()
            moves.append(move.assign(calibration=label))
        print(row.dataset, len(frame), round(monotonic()-t0, 2), flush=True)
    data = pd.concat(buf, ignore_index=True)
    primary = ctr_eval.validate(data, tasks)
    aligned(data, historical(study, root))
    previous_scores(study, data, program)
    dest.mkdir(parents=True, exist_ok=True)

    def save(name, frame):
        frame.to_csv(dest/(name+".csv"), index=False, float_format="%.15g")

    save("deletion", deletion(primary, program))
    save("diagnostics", diagnostics(pd.concat(checks, ignore_index=True)))
    save("contrasts", differences(data, program))
    means = ctr_eval.summarize(data).query("subset == 'all'")
    move = pd.concat(moves, ignore_index=True)
    keys = base.CONDITIONS+["method"]
    save("means", means.merge(move.groupby(keys)[
        ["changed","fraction","amount","absolute"]].mean().reset_index(),
        on=keys, validate="1:1"))
    for (cut, size, side), block in data.groupby(["cut","budget","direction"]):
        # All of the earlier scores are already stored in the preceding studies.
        save(f"tasks_{round(cut*100)}_{size}_{side}", block[~block.method.isin(CHECK)])
    print("matched", data.method.isin(CHECK).sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("ctr", "ird"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--program", choices=tuple(PROGRAMS), default="switch")
    args = parser.parse_args()
    program = PROGRAMS[args.program]
    dest = args.dest or Path('results')/(program.folder+'_numeric')
    default = ctr_sources.ROOT if args.study == "ctr" else Path(".cache/ird")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        evaluate(args.study, args.root or default, dest/args.study, program)
