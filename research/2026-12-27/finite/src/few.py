"""Release one unaltered agreement flag per pair (Appendix M).

A true value means the pair was missing in one assignment draw.
The vote uses a fixed weight independent of both observed counts.
Use the public number of draws at both ends and independent coins.
"""
from fractions import Fraction

from flagged import _input, _parameters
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
