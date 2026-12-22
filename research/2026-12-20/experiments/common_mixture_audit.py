"""P244. Price of a single predictive mixture on P67 heads, without test labels."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from experiments.common_mixture import Menu
from experiments.fresh_score import BUDGETS, check, masses, prepare
from experiments.ordered_regret_audit import selected
from experiments.regret_repair import top
from experiments.regret_replay import K
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.screen import HEADS


LABELS = np.arange(101, dtype=float)/10.-.5
NORMS = {k:top(5, k)/k for k in (1, 2, 5)}
EPS = 1.e-6


def positions(tag, scale, fold, seconds, n):
    seed = [236, sorted(THRESHOLDS).index(tag), ("pilot", "full").index(scale), fold, seconds]
    chosen = np.random.default_rng(seed).choice(n, size=min(n, 2048), replace=False)
    np.testing.assert_array_equal(np.sort(chosen), selected(tag, scale, fold, seconds, n))
    return chosen[:128]


def inspect(p, t, k, alpha):
    price = np.where(LABELS[None, :] >= t, K[:, None], 1.)
    menu = Menu(LABELS, p, price, NORMS[k], .5, alpha)
    result = menu.solve()
    opt, uniform = result.optimal, result.equal
    # Convert check loss at tau=.5 to absolute loss. Norm rows already average k heads.
    ratio = menu.free.price(opt.report)
    delta = 2.*(ratio-1.)*menu.free.minimum
    index = ratio.argmax()
    raw_bound = 5./k
    bound = raw_bound*(np.sqrt(K.max()/K.min()) if alpha else 1.)
    if (opt.factor > bound+1.e-5 or (not alpha and uniform.factor > bound+1.e-5)
            or (not alpha and k == 5 and abs(opt.factor-1.) > EPS)):
        raise ArithmeticError(f"Price exceeds theoretical limit {opt.factor} {bound}")
    return dict(order=result.order, mixture=opt.factor, uniform=uniform.factor,
                extra=opt.factor/result.order, absolute=delta.max(),
                base_at_worst=2.*menu.free.minimum[index], change_at_worst=delta[index],
                price=K[index], residual=opt.residual, tests=result.tests,
                ties=np.count_nonzero(opt.upper > opt.lower))


def batch(p, t, k, alpha):
    stats = pd.DataFrame([inspect(w, t, k, alpha) for w in p])
    j = stats.mixture.idxmax()
    out = dict(k=k, alpha=alpha, signals=len(stats), max_residual=stats.residual.max(),
               max_tests=stats.tests.max(), tied_prices=stats.ties.sum(),
               absolute_mean=stats.absolute.mean(), absolute_max=stats.absolute.max(),
               price=stats.price[j], base_at_worst=stats.base_at_worst[j],
               change_at_worst=stats.change_at_worst[j])
    for key in ("order", "mixture", "uniform", "extra"):
        x = stats[key]
        out.update({key+"_mean": x.mean(), key+"_max": x.max(),
                    key+"_affected": int(sum(x > 1.+EPS)),
                    key+"_ten": int(sum(x > 1.1))})
    return out


def run(root, fits, dest, tag, scale):
    if HEADS != ("mix", "mixgr", "eqgr", "mixdgr", "eqdgr"):
        raise ValueError("Head identities changed")
    roles = prepare(root, tag, scale)[0]
    folder = fits/scale/tag
    uid = check(folder, tag, scale, roles, root/tag)
    start = monotonic()
    data = []
    for role in roles:
        f = role.testfold
        bank, _ = masses(folder/f"fold{f}", uid, BUDGETS[scale], role, False)
        for j, seconds in enumerate(DURATIONS):
            pos = positions(tag, scale, f, seconds, len(role.test))+len(role.panel)
            p = np.stack([bank[h][pos, j] for h in HEADS], axis=1).astype(float)
            for k in NORMS:
                for alpha in (0., 1.):
                    summary = batch(p, THRESHOLDS[tag], k, alpha)
                    data.append(dict(catalogue=tag, scale=scale, fold=f,
                                     seconds=seconds, **summary))
            print(tag, scale, f, seconds, len(data), round(monotonic()-start, 2), flush=True)
    out = dest/scale
    out.mkdir(exist_ok=True, parents=True)
    result = pd.DataFrame(data)
    result.to_csv(out/(tag+".csv"), index=False, float_format="%.17g")
    print(result.groupby(["k", "alpha"]).mixture_max.max(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", required=True, choices=("pilot", "full"))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--fits", type=Path, default=Path(".cache/fresh"))
    parser.add_argument("--dest", type=Path, default=Path("results/common_mixture"))
    args = parser.parse_args()
    for tag in args.tags:
        run(args.root, args.fits, args.dest, tag, args.scale)
