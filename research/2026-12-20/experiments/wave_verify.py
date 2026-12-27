"""Independent fold-wise, exact-integer checks of waveform headline decisions."""
from __future__ import annotations

import numpy as np


# For any nonzero binary64 value, frexp returns an exponent of at least -1073.
# Including 53 significand bits places the least possible shift at -1126.
_UNIT = 1 << 1126


def _signed_sum(values, positive):
    """Exact signed sum in units of 2^-1126, without floating subtraction."""
    total = 0
    for first in range(0, len(values), 1 << 20):
        sl = slice(first, first + (1 << 20))
        fraction, power = np.frexp(values[sl])
        integer = np.ldexp(fraction, 53).astype(np.int64)
        integer[~positive[sl]] *= -1
        # Exponent bins hold <= 2^20 signed values of at most 27 bits each.
        # Every partial sum of either half is an exactly representable integer.
        shift = power + 1073
        hi = np.bincount(shift, weights=integer >> 26)
        lo = np.bincount(shift, weights=integer & ((1 << 26)-1))
        for pos in np.flatnonzero((hi != 0.) | (lo != 0.)):
            total += ((int(hi[pos]) << 26) + int(lo[pos])) << int(pos)
    return total


def _loss(values, labels):
    above = values >= labels
    return _signed_sum(values, above) - _signed_sum(labels, above)


def _totals(index, a, y, threshold):
    total = tail = miss = alarm = 0
    for rows in index:
        label = y[rows]
        value = a[rows]
        high = label >= threshold
        total += _loss(value, label)
        tail += _loss(value[high], label[high])
        miss += int(np.count_nonzero(high & (value < threshold)))
        alarm += int(np.count_nonzero(~high & (value >= threshold)))
    return total, tail, miss, alarm


def _check_close(actual, expected, scale):
    if np.isnan(expected) and np.isnan(actual):
        return 0.
    diff = abs(actual-expected)
    # This tolerance applies to reported magnitudes only. Decision signs below
    # must agree exactly, including a tie and the inclusive material boundary.
    if not np.isfinite(diff) or diff > 2.e-11*max(1., scale):
        raise ArithmeticError(f"Independent MAE mismatch {actual} vs {expected}")
    return float(diff)


def _check_sign(displayed, numerator):
    if (np.sign(displayed) != (int(numerator > 0) - int(numerator < 0))):
        raise ArithmeticError("Reported change has the wrong sign")


def verify(y, threshold, fold, predictions, result, *, expected_pairs=None, expected_scarcity=None):
    """Verify a single case using original outcomes, fold IDs and row forecasts."""
    y = np.asarray(y, dtype=np.float64)
    fold = np.asarray(fold)
    if (not y.size or y.ndim != 1 or not np.isfinite(y).all() or y.shape != fold.shape
            or fold.dtype.kind not in "iu" or fold.min() < 0 or not np.isfinite(threshold)):
        raise ValueError("Invalid labels, threshold or fold assignment")
    index = [np.flatnonzero(fold == k) for k in np.unique(fold)]
    sizes = [len(y), int(np.count_nonzero(y >= threshold))]
    support, = result["support"]
    if (support["threshold"] != threshold or support["folds"] != len(index)
            or [support["n"], support["high"]] != sizes):
        raise ArithmeticError("Disagreement on label support")
    scores = {r["method"]: r for r in result["scores"]}
    if len(scores) != len(result["scores"]) or scores.keys() != predictions.keys() or not scores:
        raise ValueError("Inconsistent or empty forecast list")
    sums = {}
    score_err = delta_err = 0.
    for name, values in predictions.items():
        a = np.asarray(values, dtype=np.float64)
        if a.shape != y.shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid raw forecasts for {name}")
        full, tail, miss, false = _totals(index, a, y, threshold)
        sums[name] = (full, tail)
        row = scores[name]
        if (miss != row["miss"] or false != row["false_alarm"]
                or sizes[1]-miss != row["hit"]):
            raise ArithmeticError("Threshold count mismatch")
        for metric, mass, count in zip(("overall", "tail"), sums[name], sizes, strict=True):
            mae = mass / (_UNIT*count) if count else np.nan
            score_err = max(score_err, _check_close(row[metric], mae, mae))

    checked = set()
    for row in result["pairs"]:
        key = row["method"], row["reference"]
        if key in checked or not all(name in sums for name in key):
            raise ValueError("Repeated comparison or unknown method")
        checked.add(key)
        a, b = (sums[name] for name in key)
        passed = a[0] <= b[0] and a[1] < b[1]
        material = passed and 20*a[1] <= 19*b[1]
        signal = passed and 50*a[1] <= 49*b[1]
        if (row["passed"] != int(passed) or row["material"] != int(material)
                or row["protected_2pct"] != int(signal)):
            raise ArithmeticError("Primary decision disagrees with exact binary64 totals")
        ratio = (b[1]-a[1])/b[1] if b[1] else np.nan
        _check_close(row["gain"], ratio, abs(ratio))
        if b[1]:
            _check_sign(row["gain"], b[1]-a[1])
            if a[1]:
                _check_sign(row["log_gain"], b[1]-a[1])
        for k, field in enumerate(("delta", "delta_tail")):
            n = sizes[k]
            change = a[k]-b[k]
            expected = change / (_UNIT*n) if n else np.nan
            scale = max(a[k], b[k]) / (_UNIT*n) if n else np.nan
            delta_err = max(delta_err, _check_close(row[field], expected, scale))
            if n:
                _check_sign(row[field], change)
    if expected_pairs is not None and checked != set(map(tuple, expected_pairs)):
        raise ValueError("Missing or unexpected comparisons")
    shifts = set()
    for row in result["scarcity"]:
        names = tuple(row[f] for f in ("thin_method", "thin_reference", "full_method", "full_reference"))
        if names in shifts or names[:2] not in checked or names[2:] not in checked:
            raise ValueError("Repeated or unidentified scarcity contrast")
        shifts.add(names)
        a, b, c, d = (sums[name][0] for name in names)
        overall = a-b-c+d
        _check_close(row["overall_shift"], overall/(_UNIT*sizes[0]), max(a, b, c, d)/(_UNIT*sizes[0]))
        _check_sign(row["overall_shift"], overall)
        a, b, c, d = (sums[name][1] for name in names)
        num, den = c*b-a*d, b*d
        gap = num/den if den else np.nan
        absolute = (b-a+c-d)/(_UNIT*sizes[1]) if sizes[1] else np.nan
        _check_close(row["gain_shift"], gap, abs(gap))
        _check_close(row["abs_gain_shift"], absolute, abs(absolute))
        if den:
            _check_sign(row["gain_shift"], num)
            if a and c:
                _check_sign(row["log_gain_shift"], num)
        if sizes[1]:
            _check_sign(row["abs_gain_shift"], b-a+c-d)
        if (row["nondecreasing"] != int(den > 0 and num >= 0)
                or row["growth_2pt"] != int(den > 0 and 50*num >= den)):
            raise ArithmeticError("Scarcity decision disagrees with the exact paired ratios")
    if expected_scarcity is not None and shifts != set(map(tuple, expected_scarcity)):
        raise ValueError("Missing or unexpected scarcity contrasts")
    return dict(n=sizes[0], high=sizes[1], folds=len(index), methods=len(scores),
                comparisons=len(checked), contrasts=len(shifts), changed_signs=0, max_score_error=score_err,
                max_delta_error=delta_err)
