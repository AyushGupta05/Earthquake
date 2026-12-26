"""P100. Exact small-instance comparator by repeated searches over entire forecasts."""
from fractions import Fraction as Q
from itertools import product


def forecast(drops, s, r, u):
    x, d = u, u-r
    for z, c in drops:
        # After z, the cone must not exceed c+s(t-z). If its unrestricted
        # answer is below z, this particular restriction ends at z instead.
        x = min(x, max(z, r+d*(c+s*(r-z))/(1-s*d)))
    return max(r, x)


def multipliers(sizes, kind):
    sizes = sorted(set(sizes))
    choices = [(Q(a, b), Q(1)) for a, b in zip(sizes, sizes[1:])]
    profiles = product(*choices) if kind == "all" else ([x[i] for x in choices] for i in [0, 1])
    if kind == "row":
        profiles = [[Q(1)]*len(choices)]
    if kind not in ("row", "all", "endpoints") or not sizes or len(sizes) > 10:
        raise ValueError("Unknown kind or unsupported instance size")
    for ratios in profiles:
        level = Q(1)
        values = {sizes[0]: level}
        for key, ratio in zip(sizes[1:], ratios):
            level *= ratio
            values[key] = level
        yield values


def first_bad(rows, pred, eps, profiles):
    """Direct sign on each open interval between successive breakpoints."""
    events = sorted(set(pred) | {v for a in rows for v in (a[0], a[2])})
    for l, h in zip(events, events[1:]):
        z = (l+h)/2
        active = [(r, u, y, w, k) for (r, u, y, w, k), x in zip(rows, pred)
                  if w > 0 and r < z <= x]
        for q in profiles:
            if sum(w*q[k]*(1 if y < z else 2*eps-1) for r, u, y, w, k in active) > 0:
                return l, active
    return None


def solve(rows, cap=1, lipschitz=2, eps=Q(1, 20), kind="all"):
    rows = [tuple(map(Q, a)) for a in rows]
    cap, k, eps = map(Q, (cap, lipschitz, eps))
    if (not 0 <= eps < Q(1, 2) or cap <= 0 or k < 1 or not rows or len(rows) > 50
            or any(not 0 <= u-r <= cap or w < 0 or n < 1 or n.denominator != 1
                   for r, u, y, w, n in rows)):
        raise ValueError("Invalid small example")
    s = (1-1/k)/cap
    profiles = list(multipliers([n for *_, n in rows], kind))
    drops = []
    for _ in range(len(rows)+1):
        values = [forecast(drops, s, r, u) for r, u, *_ in rows]
        bad = first_bad(rows, values, eps, profiles)
        if bad is None:
            return drops, values
        a, active = bad
        if drops and drops[-1][0] >= a:
            raise ArithmeticError("Breakpoint did not advance")
        # Direct enumeration of all potentially binding offsets at a.
        for c in sorted({(a-r)/(u-r) for r, u, *_ in active}, reverse=True):
            if all(sum(w*q[n]*(1 if y <= a else 2*eps-1) for r, u, y, w, n in active
                       if (a-r)/(u-r) < c) <= 0 for q in profiles):
                drops.append((a, c))
                break
    raise ArithmeticError("More restrictions than rows")
