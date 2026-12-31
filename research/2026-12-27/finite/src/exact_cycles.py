"""Exact small binary experiments in GROUPS.md. Standard library only.

All probabilities have integer numerators. The hidden group prior is uniform.
Conditional on the first proposal, align the right positions by that proposal.
A second proposal permutes positions within each group. Under either sign
a group's conditional likelihood depends only on its two positive counts.
"""
from collections import Counter
import csv
from fractions import Fraction
from itertools import permutations
from math import comb, factorial
from pathlib import Path
import sys


CASES = ((4, 2), (6, 2), (3, 3), (4, 3), (3, 4), (2, 5))


def group_mass(b, u, v):
    """Numerator for one ordered pair of sign arrays under the positive sign.

    Of the permutations of truth, count those with exactly h double positives.
    There are b-u-v+2h matches, each weighted by 3. Each mismatch costs 1.
    The denominator is b! * 8**b.
    """
    return factorial(v) * factorial(b-v) * sum(
        comb(u, h) * comb(b-u, v-h) * 3**(b-u-v+2*h)
        for h in range(max(0, u+v-b), min(u, v)+1)
    )


def masks(perm):
    unused = set(range(len(perm)))
    parts = []
    while unused:
        i = min(unused)
        block = 0
        while i in unused:
            unused.remove(i)
            block |= 1 << i
            i = perm[i]
        parts.append((block, block.bit_count()))
    return parts


def on_group(b):
    """One group, all assignment probabilities under theta = +1.

    The three optimal tests use likelihood-sufficient statistics. The others
    have additive votes. All tables include the second draw in the denominator.
    """
    names = ("first", "agree", "two", "union", "cycles", "groups")
    dist = {k: Counter() for k in ("one_opt", "two_opt", "groups_opt", *names)}
    B = factorial(b)
    q = range(1 << b)
    cuts = [(p, masks(p)) for p in permutations(range(b))]
    for x in q:
        u = x.bit_count()
        for y in q:
            v = y.bit_count()
            w = group_mass(b, u, v)
            first = b-2*(x ^ y).bit_count()
            dist["one_opt"][u, v, (x & y).bit_count()] += w*B
            dist["groups_opt"][((b, u, v),)] += w*B
            dist["first"][first] += w*B
            dist["groups"][(2*u-b)*(2*v-b)] += w*B
            for p, parts in cuts:
                z = sum(((y >> p[i]) & 1) << i for i in range(b))
                second = b-2*(x ^ z).bit_count()
                summary = tuple(sorted(
                    (s, (x & a).bit_count(), (y & a).bit_count())
                    for a, s in parts
                ))
                agree = sum((2*l-1)*(2*r-1) for s, l, r in summary if s == 1)
                cycles = sum((2*l-s)*(2*r-s) for s, l, r in summary)
                dist["two_opt"][summary] += w
                for name, vote in zip(names[1:5], (agree, first+second,
                                                  first+second-agree, cycles)):
                    dist[name][vote] += w
    if any(sum(d.values()) != B**2 * 8**b for d in dist.values()):
        raise ArithmeticError("one-group mass")
    return dist


def combine(name, x, y):
    if name == "one_opt":
        return tuple(i+j for i, j in zip(x, y))
    if name.endswith("_opt"):
        return tuple(sorted(x+y))
    return x+y


def flip(name, x, m):
    if name == "one_opt":
        u, v, both = x
        return u, m-v, u-both
    return tuple(sorted((s, l, s-r) for s, l, r in x))


def centered_vote(key, m):
    """Supplementary check. Multiply the all-cycle score by L*m*m*(m-1)."""
    a = sum(2*u-s for s, u, v in key)
    d = sum(2*v-s for s, u, v in key)
    length = sum(s*s for s, u, v in key)
    count = sum(s == 1 for s, u, v in key)
    return ((m-1)*sum((m*(2*u-s)-a*s)*(m*(2*v-s)-d*s) for s, u, v in key)
            +(count-1)*a*d*length)


def errors(G, b, dist):
    total = (factorial(b)**2 * 8**b)**G
    out = {}
    for name, one in dist.items():
        law = one
        for _ in range(1, G):
            new = Counter()
            for x, u in law.items():
                for y, v in one.items():
                    new[combine(name, x, y)] += u*v
            law = new
        if sum(law.values()) != total:
            raise ArithmeticError("total mass")
        if name == "two_opt":
            signs = ((centered_vote(k, G*b), w) for k, w in law.items())
            risk = sum(w*((v < 0)+(v <= 0)) for v, w in signs)
            out["cycles_count"] = Fraction(risk, 2*total)
        if name.endswith("_opt"):
            # Swapping Y signs exchanges hypotheses. Risk averages over both.
            loss = sum(min(w, law[flip(name, k, G*b)]) for k, w in law.items())
        else:
            # Odd votes with fair ties have the same risk under both signs.
            loss = law[0]+2*sum(w for k, w in law.items() if k < 0)
        out[name] = Fraction(loss, 2*total)
    if not (out["groups_opt"] <= out["two_opt"] <= out["one_opt"] <= out["first"]
            and out["groups_opt"] <= out["groups"]
            and out["two_opt"] <= min(out[k] for k in ("agree", "two", "union", "cycles", "cycles_count"))
            and max(out.values()) <= Fraction(1, 2)):
        raise ArithmeticError("Bayes ordering")
    return out


def run(folder):
    data = {b: on_group(b) for b in sorted({b for G, b in CASES})}
    Path(folder).mkdir(exist_ok=True, parents=True)
    with (Path(folder)/"cycles_exact.csv").open("w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(("groups", "size", "rule", "numerator", "denominator",
                        "error_percent"))
        for G, b in CASES:
            for name, loss in errors(G, b, data[b]).items():
                table.writerow((G, b, name, loss.numerator, loss.denominator,
                                f"{float(100*loss):.9f}"))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: exact_cycles.py OUTPUT_DIRECTORY")
    run(sys.argv[1])
