"""Release one unaltered agreement flag per pair (Appendix M).

A true value means the pair was missing in at least one assignment draw.
The vote uses a fixed weight independent of both observed counts.
Use the public number of draws at both ends and independent coins.
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from flagged import FlaggedFile, _input, _parameters, _send
from learning import _integer
from mismatch import _majorities, _parts, _transmit, _vote


def agreement_file(left, right, draws, rng):
    """Keep the first draw at t<=2, otherwise all edges seen at least t-1 times.

    Truth and draws must be iid given the design. At least half the
    rows must have certain assignments. Sample agreement alone cannot
    certify either property.
    """
    samples, _ = _input(left, right, draws, rng, None)
    t, m = samples.shape
    if t == 2:
        edges = [(i, int(j), 1+int(samples[1, i] == j))
                 for i, j in enumerate(samples[0]) if j >= 0]
    else:
        edges = [e for e in _majorities(samples) if e[2] >= t-1]
    flags = [i for i, _, hits in edges if hits < t]
    if len(edges)-len(flags) < (m+1)//2:
        raise ValueError("too few unanimous pairs")
    return _transmit(left, right, edges, flags, rng)


def agreement_vote(file, t, rng):
    """Give a flagged pair weight 1/max(t,5) with a uniform tie perturbation."""
    m, t, _ = _parameters(len(file.left), t, None)
    parts = _parts(file, rng, True)
    n, flagged = parts[-2:]
    if n-flagged < (m+1)//2 or (t == 1 and flagged):
        raise ValueError("impossible agreement counts")
    return _vote(parts, 1-Fraction(1, max(t, 5)), rng)


def literal_file(left, right, draws, rng, *, complete=False):
    """Flag every disputed first pair. Optionally add flagged fill pairs.

    The finite two-draw guarantee requires complete=False for partial files.
    The complete-file theorem covers the asymptotic mean criterion.
    """
    samples, _ = _input(left, right, draws, rng, None)
    t, m = samples.shape
    if t < 2:
        raise ValueError("at least two draws required")
    first = samples[0]
    flags = (first >= 0) & (samples[1:] != first).any(axis=0)
    if ((first >= 0) & ~flags).sum() < (m+1)//2:
        raise ValueError("too few unanimous pairs")
    if complete:
        first = first.copy()
        open_rows = first < 0
        avail = np.ones(m, dtype=bool)
        avail[first[~open_rows]] = False
        first[open_rows] = np.flatnonzero(avail)
        flags[open_rows] = True
    return _send(left, right, first, flags, rng)


def literal_vote(file, t, rng):
    """For the intact first draw, use weight 32/(t*2^t) from t=4 onwards.

    At two draws use the finite agreement vote. At three draws use the
    same weight as at two. Only t=2 without new fill pairs has the finite 25% guarantee.
    """
    m, t, _ = _parameters(len(file.left), t, None)
    parts = _parts(file, rng, True)
    n, flagged = parts[-2:]
    if t < 2 or n-flagged < (m+1)//2:
        raise ValueError("impossible agreement counts")
    weight = Fraction(32, t*(1 << t)) if t >= 4 else Fraction(1, 5)
    return _vote(parts, 1-weight, rng)


@dataclass(frozen=True)
class ThreeSymbols:
    left: np.ndarray
    right: np.ndarray
    symbol: np.ndarray


def complete_three(file, rng):
    """Provider step. Apply only to a privately shuffled binary file.

    Its two suffixes are already independent uniform orders. Pair them
    together using symbol 2 for 'ignore', then jointly shuffle all rows.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    m = len(file.left)
    labels = np.asarray(file.secondary)
    if (len(file.right) != m or not isinstance(file, FlaggedFile)
            or not _integer(file.count)
            or not 0 <= file.count <= m or labels.shape != (file.count,)
            or labels.dtype.kind != "b"):
        raise ValueError("need a shuffled binary file")
    symbols = np.full(m, 2, dtype=np.int8)
    symbols[:file.count] = labels
    perm = rng.permutation(m)
    return ThreeSymbols(np.asarray(file.left)[perm], np.asarray(file.right)[perm],
                        symbols[perm])


def unpack_three(file):
    """Analyst step before the corresponding binary-file decoder."""
    m = len(file.left)
    s = np.asarray(file.symbol)
    if (len(file.right) != m or s.shape != (m,) or s.dtype.kind not in "iu"
            or np.any(s < 0) or np.any(s > 2)):
        raise ValueError("need one symbol 0, 1 or 2 on each pair")
    live = np.flatnonzero(s < 2)
    order = np.r_[live, np.flatnonzero(s == 2)]
    return FlaggedFile(len(live), np.asarray(file.left)[order],
                       np.asarray(file.right)[order], s[live].astype(bool))
