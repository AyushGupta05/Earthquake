"""Two-draw selection by balanced accuracy with unknown class prevalence.

The analyst supplies two prediction vectors in the order of the released
feature list. For direct access use the original order. Each rule uses a
weighted covariance and one independent uniform perturbation on [-2, 2].
No prevalence, gap, features or labels are needed by the file provider.
The guarantee is asymptotic and requires both class probabilities bounded
away from zero. It does not cover ordinary accuracy at general imbalance.
"""
from dataclasses import replace
from fractions import Fraction

from choice import disagreement
from flagged import FlaggedFile, _input
from learning import _below, _vector
from mismatch import _parts
from sharp import disputed_weight
from symbols import _budget, _decode, _expand, _weight_for_rate


def _centered(x, y, cells, w):
    """Exact sparse evaluation of x' W y - (x' W 1)(1' W y)/(1' W 1)."""
    unit = int(w.denominator)
    discount = int(w.numerator)
    hits = total = left = right = raw = 0
    for i, j, common in cells:
        hits += int(common)
        a, b = int(x[i]), int(y[j])
        value = unit if common else discount
        total += value
        left += value*a
        right += value*b
        raw += value*a*b
    if 2*hits < len(x):
        raise ValueError("too few common edges")
    return Fraction(raw*total-left*right, unit*total)


def _cells(draws):
    for i, (a, b) in enumerate(zip(*draws)):
        if a >= 0:
            yield i, a, a == b
        if b >= 0 and b != a:
            yield i, b, False


def _vote(score, rng):
    h = 2*score.denominator
    return 1 if _below(rng, 2*h) < h+score.numerator else -1


def _values(plus, minus, labels, m, rng):
    if len(plus) != m:
        raise ValueError("need both prediction lists in feature order")
    return disagreement(plus, minus, rng), _vector(labels, m, True)


def balanced_file_choice(file, plus, minus, rng):
    """Decode two_file with either binary setting or a two-draw agreement_file."""
    m = len(file.left)
    binary = isinstance(file, FlaggedFile)
    x, y = _values(plus, minus, file.right, m, rng)
    # Features can be arbitrary. Only use their two predictions.
    _, _, flags, n, _ = _parts(replace(file, left=x), rng, binary)
    cells = ((i, i, not flags[i]) for i in range(n))
    return _vote(_centered(x, y, cells, disputed_weight(m, 1)), rng)


def balanced_direct_choice(plus, minus, labels, draws, rng):
    """Both observed assignments on the original row and column coordinates."""
    samples, _ = _input(plus, labels, draws, rng, None)
    if len(samples) != 2:
        raise ValueError("two assignments required")
    m = len(plus)
    x, y = _values(plus, minus, labels, m, rng)
    w = disputed_weight(m, 2)/2
    return _vote(_centered(x, y, _cells(samples), w), rng)


def balanced_marked_choice(file, plus, minus, rng, *, s=None):
    """Use s=None for compressed_file. Pass the public s for selected_file."""
    m = len(file.left)
    if len(file.marks) != m:
        raise ValueError("inconsistent mark count")
    if s is None:
        draws, rate = _expand(file.marks)
        w = _weight_for_rate(m, rate)
    else:
        s = _budget(m, s)
        draws = _decode(file.marks, s)
        w = disputed_weight(m, 1)*m/(m+s)
    x, y = _values(plus, minus, file.right, m, rng)
    return _vote(_centered(x, y, _cells(draws), w), rng)
