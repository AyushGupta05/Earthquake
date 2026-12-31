"""Independent small-array calculations for the optional public-data example."""
from itertools import permutations

import numpy as np
from numpy.testing import assert_allclose as check

from selection_data import AuthorLinker, Blocks, FLIGHT_DESIGNS, link_model, rng, similarities
from selection_eval import (assess, richer_blocks, score_rows, utility, weights)
from validation import compare


def brute_rows():
    r = rng(600)
    historical = (.8, .4)
    for m in (4, 9, 16, 33):
        pred = r.integers(2, size=(m, 5)).astype(float)
        y = (np.arange(m) % 2).astype(float)
        keys = np.column_stack((np.arange(m)//5, np.arange(m) % 3))
        for group in FLIGHT_DESIGNS:
            a, b, gs = Blocks(keys, group).pair(r, 5)
            same = a == b
            basic = score_rows(pred, y[a], y[b], same, historical)
            more, coverage = richer_blocks(pred, y[a], gs)
            integer, _ = richer_blocks(pred, y[a].astype(int), gs)
            for name in ("all", "all_count", "easy"):
                check(integer[name][0], more[name][0])
            first, both = weights(m)
            for trial in range(len(a)):
                draws = a[trial], b[trial]
                for p in draws:
                    assert sorted(p) == list(range(m))
                s = r.permutation(m)
                case = compare(pred[s].T, y[a[trial, s]], same[trial].sum())
                check(basic["count"][0][trial], case.score, atol=1e-13)
                check(basic["count"][2][trial], case.estimated, atol=1e-13)
                check(basic["count"][1][trial], basic["first"][1][trial])
                g = [z for block in gs for z in block[trial]]
                assert sum(map(len, g)) == m
                check(coverage[trial], sum(len(z) == 1 for z in g)/m)
                mean = np.zeros(m)
                for z in g:
                    for p in draws:
                        assert set(z) == set(p[z])
                    mean[z] = y[z].mean()
                diff = np.array([abs(pred[z].mean(axis=0)-y[z].mean()) for z in g])
                check(-more["bag_l1"][0][trial], diff.mean(axis=0))
                all_scores = (pred*mean[:, None]+(1-pred)*(1-mean[:, None])).mean(axis=0)
                check(more["all"][0][trial], all_scores, atol=1e-13)
                for name, copies, w in [("first", 1, 1), ("agree", 1, 0),
                                        ("frequency", 1, .5), ("fifth", 1, .2),
                                        ("binary", 1, first), ("history", 1, .5),
                                        ("two", 2, 1), ("direct", 2, both)]:
                    W = np.zeros((m, m))
                    for i in range(m):
                        if same[trial, i]:
                            W[i, a[trial, i]] = 1
                        else:
                            for p in draws[:copies]:
                                W[i, p[i]] = w/copies
                    if not W.any():
                        check(basic[name][0][trial], .5)
                        check(basic[name][1][trial], 0)
                        continue
                    W /= W.sum()
                    centered = W-np.outer(W.sum(axis=1), W.sum(axis=0))
                    # Explicit contractions avoid a BLAS dependency in this oracle.
                    cov = np.einsum("ic,ij,j->c", pred, centered, y, optimize=False)
                    hits = np.einsum("ic,ij,j->c", pred, W, y, optimize=False)
                    hits += np.einsum("ic,ij,j->c", 1-pred, W, 1-y, optimize=False)
                    check(4*cov, basic[name][1][trial], atol=1e-12)
                    check(hits, basic[name][0][trial], atol=1e-12)


def authors():
    k = np.array([["z p", "z."], ["", ""], ["abcd", "abcd"], ["b", "c"]])
    red = similarities(k[:, 0], k[:, 1], True)
    assert red[1, 1].sum() == 0 and red[0, 0, 0] == .5
    full = similarities(k[:, 0], k[:, 1], False)
    assert (full[2, 2] == 1).all()
    for reduced in (True, False):
        lr = link_model([k], reduced)
        link = AuthorLinker(k, lr, reduced, rng(99))
        best = link.match()
        order = np.argsort(link.cols)[best[link.rows]]
        def total(p):
            return sum(link.score[i, a] for i, a in enumerate(p))
        check(total(order), max(map(total, permutations(range(4)))))
        for pp in link.pair(rng(3), 20)[:2]:
            check(np.sort(pp, axis=1), np.tile(np.arange(4), (20, 1)))


def ties():
    d = np.array([[1, 1-1e-11, .9], [1, 1-1e-9, .9]])
    truth = np.array([.2, .5, .1])
    future = np.array([.7, .5, .4])
    check(utility(d, truth, future), [[.1, .15, .5, .6], [0, .3, 1, .7]])
    t = assess({"rule": (d, None, d)}, {"accuracy": truth}, {"accuracy": future}, 2)
    check(t["accuracy", "rule"][:, 0], [10, 0])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    brute_rows()
    authors()
    ties()
    print("Small shuffled scores, blocks, assignment optimum and tie controls passed.")
