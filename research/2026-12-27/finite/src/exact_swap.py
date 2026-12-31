"""Exact finite risks on the eight-row swap design at eta=1/4.

Uses all sign arrays, and checks the best unflagged decision at every
quota in the fully identified experiment by enumerating matching orbits.
Integer arithmetic throughout. No experimental data or sampling.
"""
from fractions import Fraction as Q
from itertools import permutations
from math import comb, factorial

import numpy as np

from verify_labels import truth_counts


M = 8
PATTERNS = np.arange(1 << M, dtype=np.int32)
ONES = np.array([i.bit_count() for i in range(1 << M)], dtype=np.int32)
TOTAL = 2**(2*M) * 4**M


def reorder(rows, cols):
    """Read the bits in columns cols and put them at the positions rows."""
    y = np.zeros_like(PATTERNS)
    for i, j in zip(rows, cols):
        y |= ((PATTERNS >> j) & 1) << i
    return y


def contrast(blocks):
    """Signed integer likelihood counts for the two hypotheses."""
    # Conditional on the first sample and H=blocks under the uniform
    # relabeling prior. Enumerate all equiprobable completions and coins.
    truth = truth_counts(M, M//2-2*blocks)
    diff = np.zeros((len(PATTERNS),)*2, dtype=np.int64)
    likelihood = np.array([5**(M-j)*3**j for j in range(M+1)], dtype=np.int64)
    for pi, frequency in truth.items():
        y = reorder(range(M), pi)
        mismatches = ONES[PATTERNS[:, None] ^ y]
        pos = likelihood[mismatches]
        neg = likelihood[M-mismatches]
        assert pos.sum() == neg.sum() == TOTAL
        diff += frequency*(pos-neg)
    mass = TOTAL*sum(truth.values())
    assert np.abs(diff).sum() <= 2*mass < 2**63
    return diff, mass


def bayes(difference, mass):
    return Q(1, 2)-Q(int(np.abs(difference).sum()), 4*mass)


def transpositions(k, a, b):
    """Generate maps of column tuples that preserve conditional risk.

    Select the first k fixed left rows, the first a of block A and the
    first b of B. Permutations of fixed pairs preserving this subset act
    on both sides. In each block the selected left rows and all right
    columns may each be permuted independently.
    """
    n = k+a+b

    def move(left=None, right=None):
        positions = list(range(n))
        names = list(range(M))
        for vector, edge in ((positions, left), (names, right)):
            if edge is not None:
                i, j = edge
                vector[i], vector[j] = vector[j], vector[i]
        return positions, names

    for i in range(3):
        edge = (i, i+1)
        if i+1 < k:
            yield move(edge, edge)
        if i >= k:
            yield move(None, edge)
    for count, pos, col in ((a, k, 4), (b, k+a, 6)):
        if count == 2:
            yield move((pos, pos+1))
        yield move(None, (col, col+1))


def representatives(k, a, b):
    moves = list(transpositions(k, a, b))
    seen = set()
    for first in permutations(range(M), k+a+b):
        if first in seen:
            continue
        start = len(seen)
        seen.add(first)
        stack = [first]
        while stack:
            cols = stack.pop()
            for positions, names in moves:
                candidate = tuple(names[cols[p]] for p in positions)
                if candidate not in seen:
                    seen.add(candidate)
                    stack.append(candidate)
        yield first, len(seen)-start


def unflagged():
    diff, mass = contrast(2)
    # The two total sign counts and prefix 2x2 contingency table
    # characterize the orbits of the private shuffles.
    base = (ONES[:, None]*9+ONES)*9**3
    hist = np.zeros(9**5, dtype=np.int64)
    best = [Q(1)]*9
    choices = [None]*9
    covered = [0]*9
    count = 0
    for k in range(5):
        for a in range(3):
            for b in range(a+1):
                # Exchanging the two entire blocks gives the b>a cases.
                mult = comb(4, k)*comb(2, a)*comb(2, b)*(1+(a != b))
                rows = tuple(range(k))+tuple(range(4, 4+a))+tuple(range(6, 6+b))
                n = len(rows)
                left = (PATTERNS & sum(1 << i for i in rows))[:, None]
                fixed = base+81*ONES[left]
                for cols, size in representatives(k, a, b):
                    right = reorder(rows, cols)
                    codes = fixed+9*ONES[right]+ONES[left & right]
                    hist.fill(0)
                    np.add.at(hist, codes, diff)
                    risk = bayes(hist, mass)
                    if risk < best[n]:
                        best[n] = risk
                        choices[n] = (rows, cols)
                    covered[n] += size*mult
                    count += 1
    assert covered == [comb(8, n)**2*factorial(n) for n in range(9)]
    print("Representatives:", count, "matchings:", sum(covered))
    for n, risk in enumerate(best):
        print(n, risk, float(risk), choices[n])
    return best


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without optimization to enable assertions")
    direct = [bayes(*contrast(h)) for h in range(3)]
    for h, risk in enumerate(direct):
        print("Direct, H =", h, risk, float(risk))
    assert direct == [Q(j, 2**25) for j in (10014291, 9624447, 9310032)]
    choices = unflagged()
    assert min(choices) == choices[6] == direct[1]
    gap = min(choices)-direct[2]
    assert gap == Q(314415, 2**25)
    print("Conditional gap at H=2:", gap)
    for t in (1, 2, 4, 8):
        p = 1-Q(1, 2**(t-1))
        risk = sum(direct[j]*comb(2, j)*p**j*(1-p)**(2-j) for j in range(3))
        # With one label, keep the first sample grouped as if at most
        # one block had been identified, using the two-slot suffix.
        one = (1-p)**2*direct[0]+(1-(1-p)**2)*direct[1]
        assert one-risk == p**2*gap
        print(t, "draws: direct/binary", risk, float(risk),
              "unflagged", one, float(one))
