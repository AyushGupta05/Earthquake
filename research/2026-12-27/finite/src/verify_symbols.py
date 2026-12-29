"""Deterministic checks for two draws and an alphabet of possible marks.

The enumerations use value-independent routing only. They do not establish
the asymptotic risk comparison.
"""
from fractions import Fraction as Q
from itertools import combinations, product

import numpy as np

from sharp import _curve
from symbols import _compact, _decode, _encode, _unpack, profile_size


def positions():
    """All ordered pairs of partial assignments through four rows."""
    exact = arcs = loops = profiles = 0
    for m in range(2, 5):
        choices = [p for p in product(range(-1, m), repeat=m)
                   if len({j for j in p if j >= 0}) == m-p.count(-1)]
        rows = np.arange(m, dtype=np.intp)
        # Include m permanent positions for a separate test of metadata.
        extended = np.tile(np.arange(2*m), (2, 1))
        for pair in product(choices, repeat=2):
            draws = np.array(pair, dtype=np.intp)
            common = (draws[0] == draws[1]) & (draws[0] >= 0)
            route, marks = _encode(draws, None)
            assert max(marks) < 8*m
            order = rows[::-1]
            decoded = _decode(marks[order], None)
            got = np.where(decoded < 0, -1, route[order][decoded])[:, order]
            assert np.array_equal(draws, got)
            exact += 1

            # Every subset of second-only edges can be selected by sampling rows.
            avail = rows[(draws[1] >= 0) & ~common].tolist()
            for s in range(len(avail)+1):
                for active in combinations(avail, s):
                    first, code = _encode(draws, list(active))
                    assert max(code) < 3+12*s
                    want = np.full_like(draws, -1)
                    want[0] = draws[0]
                    want[1, common] = draws[0, common]
                    want[1, list(active)] = draws[1, list(active)]
                    decoded = _decode(code[order], s)
                    got = np.where(decoded < 0, -1, first[order][decoded])[:, order]
                    assert np.array_equal(want, got)
                    loops += sum(int(first[i] == draws[1, i]) for i in active)
                    arcs += 1

            extended[:, :m] = draws
            route, code = _compact(extended)
            assert 0 <= min(code) <= max(code) < profile_size(2*m)
            decoded = _unpack(code[::-1])
            got = np.where(decoded < 0, -1, route[::-1][decoded])[:, ::-1]
            assert np.array_equal(got, extended)
            profiles += 1
    print("Two draws, all rank codes:", exact)
    print("Alternative encodings:", arcs, "including filled loops:", loops)
    print("Compact codes with additional common positions:", profiles)

def projection():
    x = Q(".11782")
    info = _curve(2, x)[0]
    nu = Q(17, 72)*x-Q(1, 72)
    prob = (x-nu)/(1-x)
    y = Q(".1193986461")
    jy, slope, _ = _curve(2, y)
    lower = jy-abs(slope)/144
    assert lower > Q(".472079483")
    bound = (1-x)/2-2*(info-lower)/prob**2
    assert bound > Q(".4407")
    print("Necessary fraction above .4407:", float(bound))
    p = 11
    for a, b, c in combinations(range(p), 3):
        assert ((c-a)*(b*b-a*a)-(b-a)*(c*c-a*a)) % p
    # Two cycles, with or without a simultaneous transposition of columns.
    edges = {(i, i//p*p+(i+h) % p) for i in range(2*p) for h in (0, 1)}
    minimum = len(edges)
    n = 0
    columns = [(-1, -1), *combinations(range(2*p+2), 2)]
    for i, j in combinations(range(2*p), 2):
        left = {i: j, j: i}
        for a, b in columns:
            right = {a: b, b: a}
            moved = {(left.get(r, r), right.get(k, k)) for r, k in edges}
            minimum = min(minimum, len(edges ^ moved))
            n += 1
    assert minimum == 4
    print("Cycle swaps:", n, "smallest symmetric difference:", minimum)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    projection()
    positions()
