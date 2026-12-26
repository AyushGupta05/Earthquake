"""Small finite checks for the weak-association results. No measured records."""
from __future__ import annotations

import csv
import hashlib
import io
import sys
from collections import Counter
from fractions import Fraction as Q
from itertools import permutations, product
from math import comb, factorial, isqrt, perm
from pathlib import Path

from experiments.wave_mean import outward
from experiments.wave_mean_math import C, cdf, root

ROOT = Path(__file__).resolve().parents[1]
PLAN = "e2dfc18b7f95d78a912f00cc176be34e9916ee3d099c2b22ec7a1132960d479f"
LABELS = "4a6350ae8b9eff8b47572b0dcadddb6edf7250b1fbb33927cc31fecb6611d059"
RESULT = ROOT/"results"/"wave"/"blocks.csv"


def check(condition, message):
    if not condition:
        raise ArithmeticError(message)


def audit_labels():
    src = RESULT.with_name("label_links.csv")
    check(hashlib.sha256(src.read_bytes()).hexdigest() == LABELS, "Changed earlier exposure study")
    totals = {}
    keys = set()
    with src.open() as f:
        for row in csv.DictReader(f):
            if row["budget"] != "full" or row["subset"] != "high" or row["stage"] == "distance":
                continue
            k = row["tag"], row["stage"]
            key = k + (int(row["fold"]),)
            check(key not in keys and row["true_pairs"] == row["exact_correct"], "Invalid support")
            keys.add(key)
            totals.setdefault(k, Counter()).update({
                z: int(row[z]) for z in ("events", "levels", "unshared_levels")})
    wanted = product(("chile", "geofon", "instance", "stead", "cwa"), ("center", "temporal"), range(5))
    check(keys == set(wanted), "Incomplete table")
    return {k: (r["events"], r["levels"], r["unshared_levels"]) for k, r in totals.items()}


def local_energy(sizes, beta):
    """Squared Gaussian signal at local scale. Exact for known links."""
    if (not sizes or any(type(m) is not int or m < 1 for m in sizes)
            or type(beta) not in (Q, int) or not 0 <= beta < 1):
        raise ValueError("Need positive integer block sizes and rational coefficient in [0,1)")
    return 2*len(sizes)*Q(beta)**2


def projection(sizes, beta):
    """Upper bound on Le Cam distance, using exact rational and interval arithmetic."""
    energy = local_energy(sizes, beta)
    if not beta or max(sizes) == 1:
        return Q(0), Q(0)
    k = len(sizes)
    d = Q(beta)**2
    # The product of cycle second moments, minus a projection lower bound.
    a = 1/((1-d)**2*(1-d*d))
    b = 1+2*d/(1+d)
    residual = root(a**k-b**k).right()/2
    var = 4*sum(1-Q(1, n) for n in sizes)
    variation = C.right()*root(var*d*d/energy).right()
    return residual, variation


def series(sizes, beta):
    """Enclose the minimax sign error by comparing entire binary experiments."""
    strength = root(local_energy(sizes, beta))
    residual, variation = projection(sizes, beta)
    radius = min(Q(1), residual+variation)
    lo = cdf(-strength.right()).left()
    hi = cdf(-strength.left()).right()
    return (strength.left(), strength.right(), residual, variation,
            max(Q(0), lo-radius), min(Q(1, 2), hi+radius))


def sign_counts(m):
    """Multiplicity of the exact squared normalized sum of m fair signs."""
    if type(m) is not int or m <= 0:
        raise ValueError("Expected a nonempty block")
    out = Counter()
    for i in range(m+1):
        out[Q((m-2*i)**2, m)] += comb(m, i)
    return out


def levels(sizes):
    """Distribution of the squared length of the observable context vector."""
    local_energy(sizes, Q(0))
    law = Counter({Q(0): 1})
    for m in sizes:
        component = sign_counts(m)
        for _ in range(2):
            step = Counter()
            for x, a in law.items():
                for y, b in component.items():
                    step[x+y] += a*b
            law = step
    total = 4**sum(sizes)
    check(sum(law.values()) == total, "Missing context patterns")
    return {s: Q(v, total) for s, v in law.items()}


def cycle_counts(mapping):
    """Cycle sizes of an assignment on range(m)."""
    m = len(mapping)
    if not m or sorted(mapping) != list(range(m)):
        raise ValueError("Need one permutation")
    seen = set()
    answer = Counter()
    for i in range(m):
        if i not in seen:
            j, size = i, 0
            while j not in seen:
                seen.add(j)
                size += 1
                j = mapping[j]
            answer[size] += 1
    return answer


def moment(cycles, q):
    """Cross second moment for the two-station model for a fixed relative permutation."""
    result = Q(1)
    for j, r in cycles.items():
        result *= (1+q**j)**(2*r)
    return result


def prescriptions(law, k):
    """Range of counts for all prescriptions of k distinct images (including zeros)."""
    m = len(law[0])
    if not 1 <= k <= m or any(sorted(p) != list(range(m)) for p in law):
        raise ValueError("Invalid matching law")
    counts = []
    for args in permutations(range(m), k):
        c = Counter(tuple(p[i] for i in args) for p in law)
        if len(c) != perm(m, k):
            counts.append(0)
        counts.extend(c.values())
    return min(counts), max(counts)


def finite_separation():
    """Two lists with exactly the same one-, two- and three-assignment marginals."""
    from experiments.wave_mean_math import exp_at
    from experiments.wave_mean_risk import conditional, signed_risk

    p = 65537
    check(all(p % i for i in range(2, isqrt(p)+1)), "Field size must be prime")
    m = p+1
    size, d = perm(m, 3), Q(1, 256)
    # Two independent fully shuffled label blocks of m events each.
    info = ((1-d)**(-2)/(1-d*d))**2-1
    gap = (Q(598, 10)-305*Q(156, 100)*info)/10**6
    # One block suffices for a maximum over the projective group.
    context = exp_at(-Q(m, 1024)).right()**4
    error = (exp_at(-m*d/16).right() +
             size*(context+exp_at(-25*m*d/64).right()))
    reference, high = conditional(0, reference=True)
    c = signed_risk(False)
    w = signed_risk(True)
    upper = [max(x.right(), (1-error)*x.right()+error*y.right())
             for x, y in zip(c, w, strict=True)]
    slack = reference.left()-upper[0], Q(19, 20)*high.left()-upper[1]
    check(0 < gap and 0 < error < 1 and min(slack) > 0,
          "Unresolved finite comparison")
    return dict(info_upper=info, dual_excess_lower=gap, error_upper=error,
                overall_upper=upper[0], high_upper=upper[1],
                overall_slack_lower=slack[0], high_slack_lower=slack[1])


def projection_table():
    """Two asymptotic sequences at constant signal, with one very large block allowed."""
    rows = io.StringIO(newline="")
    writer = csv.writer(rows, lineterminator="\n")
    writer.writerow(("design", "blocks", "events", "training_beta", "strength_lo",
                     "strength_hi", "projection_upper", "length_upper", "error_lo", "error_hi"))
    for k in (4, 16, 64, 256, 1024, 4096):
        # The same coefficient and 4k events under every arrangement at this k.
        beta = Q(1, 2*isqrt(k))
        for design, sizes in (("equal", (4,)*k),
                              ("unequal", (3*k+1,)+(1,)*(k-1)),
                              ("known", (1,)*(4*k))):
            check(sum(sizes) == 4*k, "Different sample sizes")
            lo, hi, a, b, left, right = series(sizes, beta)
            writer.writerow((design, len(sizes), sum(sizes), str(beta), outward(lo),
                             outward(hi, True), outward(a, True), outward(b, True),
                             outward(left), outward(right, True)))
    return rows.getvalue()


def verify():
    plan = ROOT/"docs"/"wave-blocks-plan.md"
    check(hashlib.sha256(plan.read_bytes()).hexdigest() == PLAN, "Changed study scope")
    counts = audit_labels()
    check(counts[("chile", "center")] == (9, 9, 9), "Different training support")
    for m in range(1, 8):
        cycles = [cycle_counts(p) for p in permutations(range(m))]
        for j in range(1, m+1):
            for a in range(1, m//j+1):
                check(sum(perm(c[j], a) for c in cycles)*j**a == factorial(m),
                      "Incorrect factorial moment")
    text = projection_table()
    if sys.argv[1:] == ["--verify"]:
        check(text.encode("ascii") == RESULT.read_bytes(), "Different projection bounds")
        print("Verified projection bounds, cycle moments and training counts")
        for name, value in finite_separation().items():
            print(name, outward(value, name.endswith("_upper")))
        for key, triple in sorted(counts.items()):
            print(*key, *triple)
    elif not sys.argv[1:]:
        sys.stdout.write(text)
    else:
        raise SystemExit("Usage: python -m experiments.wave_blocks [--verify]")


if __name__ == "__main__":
    verify()
