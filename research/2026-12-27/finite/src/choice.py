"""Model selection with two fixed classifiers, Appendix N.

The analyst sees paired and unused values. Inputs are precomputed
predictions on the released feature list, in its released order.
Selectors return +1 for the first classifier and -1 for the second.
predict_complements can also return a constant prediction.
"""
from dataclasses import replace
from fractions import Fraction
from math import isqrt

import numpy as np

from directional import File
from few import agreement_vote
from learning import _below, _integer, _vector


def disagreement(plus, minus, rng):
    """Keep the first prediction on disagreement; independently randomize ties."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    m = len(plus)
    a = _vector(plus, m, True).astype(np.int8)
    b = _vector(minus, m, True).astype(np.int8)
    ties = a == b
    a[ties] = 2*rng.integers(0, 2, size=int(ties.sum()), dtype=np.int8)-1
    return a


def _score(left, right, n):
    """Integer numerator and denominator including the correction for imbalance."""
    m = len(left)
    raw = sum(int(a)*int(b) for a, b in zip(left[:n], right[:n]))
    if 4*n > 3*m:
        return raw, 1
    p = m//8
    estimate = sum(map(int, right[:p]))
    difference = sum(map(int, left[p:2*p]))-sum(map(int, left[n:n+p]))
    return 4*p*raw-estimate*difference, 4*p


def choose(file, plus, minus, rng):
    """Use an unflagged file of all unanimous pairs; no balance promise needed.

    file.left contains the features, file.right their candidate labels.
    plus and minus are +/-1 predictions from classifiers fixed before validation.
    The provider should use hard_file(..., rule="unanimous").
    """
    if hasattr(file, "secondary"):
        raise ValueError("choose needs a plain unanimous file, not an agreement file")
    m, n = len(file.left), file.count
    if m < 8 or not _integer(n) or not (m+1)//2 <= n <= m:
        raise ValueError("need m >= 8 and a majority of unanimous pairs")
    if len(plus) != m:
        raise ValueError("predictions must follow every released feature")
    b = _vector(file.right, m, True)
    a = disagreement(plus, minus, rng)
    if _below(rng, 2):
        a, b = b, a
    s, d = _score(a, b, int(n))
    return 1 if _below(rng, 2*d) < d+s else -1


def choose_agreement(file, plus, minus, t, rng):
    """Balanced margin. Use an agreement_file and its public number of draws.

    The finite comparison uses t=2. This decodes the literal agreement mark,
    not the level code of flagged_file. Randomize ties only after the release.
    """
    if not hasattr(file, "secondary"):
        raise ValueError("agreement marks are required")
    if len(plus) != len(file.left):
        raise ValueError("predictions must follow every released feature")
    signs = disagreement(plus, minus, rng)
    return agreement_vote(replace(file, left=signs), t, rng)


def choose_nested(file, plus, minus, rng):
    """Balanced labels. Use the entire first assignment as a plain file.

    Assumes plus >= minus everywhere. Fit neither classifier to these lists.
    For the reverse inclusion exchange their names and negate the decision.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    m, n = len(file.left), file.count
    if (hasattr(file, "secondary") or m < 2 or not _integer(n)
            or not (m+1)//2 <= n <= m):
        raise ValueError("need a plain file of the first assignment")
    a, b = _vector(plus, m, True), _vector(minus, m, True)
    y = _vector(file.right, m, True)
    if np.any(a < b):
        raise ValueError("the first positive set must contain the second")
    score = sum(int(v) if u != w else -int(v)
                for u, w, v in zip(a[:n], b[:n], y[:n]))
    return (1 if score > 0 else -1) if score else 2*_below(rng, 2)-1


def unanimous_draws(m, max_unrelated=1):
    """Sufficient plain draw count at c=1 for mean selection error <= 25%.

    Only for the model of Appendix N. The supplied number in [0, 1] must
    bound the magnitude of the population loss difference on an unrelated
    pair. It is a promise, not an observed estimate. Use a Fraction to
    specify a decimal boundary exactly. The default makes no balance
    assumption. Use that many draws and choose_unanimous, not choose.
    """
    if not _integer(m) or int(m) < 10_000:
        raise ValueError("the certificate starts at 10,000 rows")
    if _integer(max_unrelated):
        max_unrelated = int(max_unrelated)
    if (not isinstance(max_unrelated, (int, float, Fraction))
            or isinstance(max_unrelated, bool) or not 0 <= max_unrelated <= 1):
        raise ValueError("the bound must be a real number in [0,1]")
    m = int(m)
    squared = Fraction(max_unrelated)**2*m
    if squared <= Fraction(12, 1000)**2:
        return 3

    def ceiling_root(x):
        z = isqrt(x.numerator//x.denominator)
        return z + (z*z < x)

    by_promise = 5+ceiling_root(25*squared)
    # Binary signs also imply |ab| <= (1+1/sqrt(m))^2 / 4.
    by_support = (30+ceiling_root(Fraction(25*(m+1)**2, m))+3)//4
    return min(by_promise, by_support)


def choose_unanimous(file, plus, minus, rng):
    """Product majority on a plain unanimous release with fair ties."""
    m, n = len(file.left), file.count
    if (hasattr(file, "secondary") or m < 2 or not _integer(n)
            or not (m+1)//2 <= n <= m):
        raise ValueError("use the plain unanimous release")
    if len(plus) != m:
        raise ValueError("predictions must follow every released feature")
    a = disagreement(plus, minus, rng)
    y = _vector(file.right, m, True)
    vote = sum(int(x)*int(b) for x, b in zip(a[:n], y[:n]))
    return (1 if vote > 0 else -1) if vote else 2*_below(rng, 2)-1


def predict_complements(file, plus, minus, rng, *, product_threshold=None):
    """Return ('candidate', +/-1) or ('constant', +/-1) for opposite classifiers.

    Requires h_minus = -h_plus on the entire feature space. The validation
    array only allows checking the observed rows. Use a plain unanimous file.
    With c=1, m>=10,000 and at least 55 iid draws, the default attains 25%
    normalized mean excess relative to the better candidate. This is not
    the fresh classification error. The guarantee assumes Appendix N's model.

    Supplying a positive integer product_threshold uses the corrected selector
    and the shrinking-tolerance switch instead. That guarantee is asymptotic
    for sufficiently large constants only. It has no 55-draw certificate.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    m, n = len(file.left), file.count
    if (hasattr(file, "secondary") or not _integer(n)
            or m < 8 or not (m+1)//2 <= n <= m):
        raise ValueError("use a plain unanimous file with m >= 8")
    p = _vector(plus, m, True)
    q = _vector(minus, m, True)
    if np.any(p == q):
        raise ValueError("classifiers must be complementary everywhere")
    y = _vector(file.right, m, True)
    total = sum(map(int, y))
    if product_threshold is None:
        switch = total**2 > 25*m
        selector = choose_unanimous
    else:
        switch = _switch(p, total, product_threshold, rng)
        selector = choose
    if switch:
        return "constant", (1 if total > 0 else -1)
    return "candidate", selector(file, p, q, rng)


def _switch(p, total, threshold, rng):
    """An independent Bernoulli ticket with probability min(1, m*Abar²*Ybar²/H²)."""
    if not _integer(threshold) or threshold <= 0:
        raise ValueError("the product threshold must be a positive integer")
    return _below(rng, int(threshold)**2*len(p)**3) < (sum(map(int, p))*total)**2


def _level_weights(t, m, scale, calibrated):
    """Return vote weights w and bias coefficients d for hit counts 0..t.

    Small draw counts relative to the chosen asymptotic constant may give
    weights outside [0,1] or break the adjacent bound. Reject these settings.
    """
    if (not all(_integer(z) for z in (m, t, scale)) or scale < 1 or not 8 <= t <= m):
        raise ValueError("need positive integer scale and integer 8 <= t <= m")
    t, m, K = int(t), int(m), int(scale)
    G = 384*t*m**3
    w, d = [Fraction(0)]*(t+1), [Fraction(0)]*(t+1)
    w[t] = Fraction(1)
    if calibrated:
        d[t-1] = Fraction(2, t-1)
        z = 8*K*G//((t-1)*(t-2))
        if z > G:
            raise ValueError("too few draws for this scale")
        d[t-2] = Fraction(z, G)
        for i in range(t-3, 0, -1):
            z = 8*K*(t-i)*z*z//(i*G)
            if z > G:
                raise ValueError("too few draws for this scale")
            d[i] = Fraction(z, G)
        # Use rounded d but exact adjacent ratios in the calibration identity.
        for i in range(1, t+1):
            w[i] = d[i]+Fraction(i-1, 2*(t-i+1))*d[i-1]
        if max(w) > 1 or w[t] != 1:
            raise ValueError("too few draws for this scale")
    else:
        z = G
        for i in range(t-1, 0, -1):
            z = 2*K*(t-i)*z*z//(i*G)
            if z > G:
                raise ValueError("too few draws for this scale")
            w[i] = Fraction(z, G)
    for i in range(1, t):
        if 2*K*(t-i)*w[i+1]**2 > i*(w[i]+Fraction(1, G)):
            raise ValueError("draws and scale violate the adjacent weight bound")
    return w, d


def _weighted_score(a, y, prim, sec, w, d):
    raw = sum(int(a[i])*int(y[i]) for i in prim)
    extra = sum(int(a[i])*int(y[i]) for i in sec)
    pilot = prim[:len(a)//8]
    ab = Fraction(sum(int(a[i]) for i in pilot)*sum(int(y[i]) for i in pilot),
                  len(pilot)**2)
    return raw+w*extra-len(sec)*d*ab


def _mixed(file, plus, minus, t, rng, scale, threshold, *, clip_excess=False):
    if not isinstance(rng, np.random.Generator):
        raise TypeError("supply an independent NumPy Generator")
    m, n = len(file.left), file.count
    calibrated = threshold is None or clip_excess
    w, d = _level_weights(t, m, scale, calibrated)
    flags = np.asarray(getattr(file, "secondary", None))
    if (not _integer(n) or not 0 <= n <= m or flags.dtype.kind != 'b'
            or flags.shape != (int(n),)):
        raise ValueError("use an uncapped flagged_file release")
    n, t = int(n), int(t)
    prim, sec = np.flatnonzero(~flags), np.flatnonzero(flags)
    j = len(sec) % t
    if (len(prim) < (m+1)//2
            or (len(sec) and (not j or m-len(prim) < t))):
        raise ValueError("inconsistent primary or secondary count")
    p, q = _vector(plus, m, True), _vector(minus, m, True)
    y = _vector(file.right, m, True)
    if threshold is None:
        a = disagreement(p, q, rng)
    else:
        if np.any(p == q):
            raise ValueError("classifiers must be complementary everywhere")
        a = p
        total = sum(map(int, y))
        if _switch(a, total, threshold, rng):
            return "constant", (1 if total > 0 else -1)
    if _below(rng, 2):
        # Treat all secondary observations as unused in this branch.
        unused = np.concatenate((sec, np.arange(n, m)))
        xidx = np.concatenate((prim, rng.permutation(unused)))
        yidx = np.concatenate((prim, rng.permutation(unused)))
        reduced = File(len(prim), np.asarray(file.left)[xidx], y[yidx])
        signs = a[xidx].astype(np.int8)
        decision = choose(reduced, signs, -signs, rng)
    else:
        s = _weighted_score(a, y, prim, sec, w[j], d[j])
        ticket = _below(rng, 2*s.denominator)
        decision = 1 if ticket < s.denominator+s.numerator else -1
    return "candidate", decision


def choose_calibrated(file, plus, minus, t, rng, *, scale):
    """Selection with sqrt(m)*|ab| bounded, using flagged_file without a cap.

    Asymptotic signed guarantee for sufficiently large fixed scale K, then
    sufficiently many draws t, under the assumptions of Appendix N. No
    finite guarantee is implied by accepting the arguments.
    """
    return _mixed(file, plus, minus, t, rng, scale, None)[1]


def predict_flagged_complements(file, plus, minus, t, rng, *, scale,
                                product_threshold, clip_excess=False):
    """Binary-file prediction with no balance assumption, h_minus = -h_plus.

    Use flagged_file without a cap. For asymptotic mean excess, first take
    sufficiently large product_threshold H, then sufficiently large scale K.
    clip_excess=True uses a calibrated base selector for loss clipped at zero.
    Returns ('candidate', +/-1) or ('constant', +/-1). No finite guarantee.
    """
    if product_threshold is None:
        raise ValueError("a product threshold is required")
    if not isinstance(clip_excess, bool):
        raise TypeError("clip_excess must be Boolean")
    return _mixed(file, plus, minus, t, rng, scale, product_threshold,
                  clip_excess=clip_excess)
