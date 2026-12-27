"""Exact inference and partial alignment for the four-block example."""

import ctypes as ct
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.special import logsumexp

NAMES = ("Global", "Split", "None", "Full")
DESIGNS = NAMES[:2]
POINTS = (("Selective", 0.018, 0.70), ("Broad", 0.0025, 0.24))
SIZES = {31: 65536, 127: 65536, 509: 65536, 2039: 32768}
SEED, BATCH, TAU = 20261227, 128, 0.5
MASKS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(bool)


class Native:
    """Compile in a temporary directory."""

    def __init__(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "cyclic.so"
            subprocess.run([
                os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-ffp-contract=off",
                "-fPIC", "-shared", str(Path(__file__).with_name("cyclic.cpp")), "-o", str(lib)
            ], check=True)
            self.dll = ct.CDLL(str(lib))
        for fun, dtype in ((self.dll.global_sum, np.float64), (self.dll.global_max, np.int32)):
            ptr = np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))
            fun.argtypes = (ct.c_int32, ct.c_int32, ptr, ptr)
            fun.restype = None

    @staticmethod
    def doubled(x):
        if x.ndim != 3 or x.shape[1] != 4 or not 1 < x.shape[-1] <= 40000:
            raise ValueError("expected n x 4 x m with 1 < m <= 40000")
        if x.size >= 2**30:
            raise ValueError("batch exceeds native index range")
        return np.ascontiguousarray(np.concatenate((x, x), axis=-1))

    def totals(self, x):
        buf = self.doubled(x)
        y = np.empty(len(x))
        self.dll.global_sum(len(x), x.shape[-1], buf, y)
        return y

    def maxima(self, x):
        if np.max(np.abs(x.astype(float))) > x.shape[-1]:
            raise ValueError("expected signed correlation sums")
        buf = self.doubled(x)
        y = np.empty((len(x), 5), dtype=np.int32)
        self.dll.global_max(len(x), x.shape[-1], buf, y)
        return y


def cyclic_dots(left, right):
    """All integer dot products sum_i left[i] right[(i+s) mod m]."""
    m = left.shape[-1]
    n = next_fast_len(2 * m - 1, real=True)
    a = rfft(left.astype(float), n=n, workers=1)
    b = rfft(right.astype(float), n=n, workers=1)
    corr = irfft(a.conj() * b, n=n, workers=1)
    z = corr[..., :m].copy()
    z[..., 1:] += corr[..., n - m + 1:]
    exact = np.rint(z)
    if not np.max(np.abs(exact - z)) < 1e-6 or np.max(np.abs(exact)) > m:
        raise ArithmeticError("FFT result outside integer tolerance")
    return exact.astype(np.int32)


def streams(m, j, seed=SEED):
    # Independent diagnostic stream randomizes observed shift origins for ties.
    gen = np.random.PCG64
    return (np.random.Generator(gen(np.random.SeedSequence(entropy)))
            for entropy in ([seed, m, j], [seed, m, j, 1]))


def generate(rng, n, m, a):
    """Aligned rows at theta=+1. Inference exploits group invariance."""
    if m % 2 != 1 or m < 3:
        raise ValueError("odd m >= 3 required")
    size = n, 4, m
    rho = math.sqrt(math.log(m) / m)
    eps = TAU / math.sqrt(4 * m)
    left = 2 * rng.integers(0, 2, size=size, dtype=np.int8) - 1
    right = left * np.where(rng.random(size) < (1 + rho) / 2, 1, -1).astype(np.int8)
    anchor = cyclic_dots(left, right)
    x = 2 * rng.integers(0, 2, size=size, dtype=np.int8) - 1
    v = np.where(rng.random(size) < (1 + eps * (x - a)) / 2, 1, -1).astype(np.int8)
    return anchor, cyclic_dots(x, v), x.sum(axis=2)


def log_partition(z, native):
    """Sum each prior likelihood up to constants independent of theta."""
    center = z.max(axis=2, keepdims=True)
    mass = native.totals(np.exp(z - center))
    if not np.all(np.isfinite(mass) & (mass > 1e-200)):
        raise ArithmeticError("ill-conditioned partition sum")
    global_log = np.log(mass) + center[:, :, 0].sum(axis=1)
    split_log = logsumexp(z[:, 0] + z[:, 1], axis=1) + logsumexp(z[:, 2] + z[:, 3], axis=1)
    return global_log, split_log


def posterior(anchor, task, xsum, a, native):
    """Signed posterior means with a fair sign prior (zero true shifts)."""
    n, _, m = anchor.shape
    rho = math.sqrt(math.log(m) / m)
    eps = TAU / math.sqrt(4 * m)
    h = math.atanh(rho) * anchor
    pos = math.atanh(eps / (1 - a * eps))
    neg = math.atanh(-eps / (1 + a * eps))
    # The sign-averaged log term depends only on the right category counts.
    q = ((pos - neg) / 2) * task
    offset = ((pos + neg) / 2) * xsum.sum(axis=1)
    plus = log_partition(h + q, native)
    minus = log_partition(h - q, native)
    hidden = [np.tanh(offset + (p - t) / 2) for p, t in zip(plus, minus)]
    return np.column_stack((*hidden, np.zeros(n), np.tanh(offset + q[:, :, 0].sum(axis=1))))


def translate(x, shifts):
    """Observed score at s is the original score at s minus the true shift."""
    m = x.shape[-1]
    return np.take_along_axis(x, (np.arange(m) - shifts[..., None]) % m, axis=2)


def true_shifts(uv, m, design):
    u, v = uv.T
    if design == "Global":
        return np.column_stack((u, v, u + v, u + 2 * v)) % m
    if design != "Split":
        raise ValueError(design)
    return np.column_stack((u, u, v, v))


def rank(mask, design):
    if design == "Global":
        return np.minimum(2, mask.sum(axis=-1))
    if design == "Split":
        return mask.reshape(*mask.shape[:-1], 2, 2).any(axis=-1).sum(axis=-1)
    raise ValueError(design)


def criteria(sums, sizes, ranks, m, penalty):
    rho = math.sqrt(math.log(m) / m)
    return (math.atanh(rho) * sums
            + (m / 2 * math.log1p(-rho**2) - penalty) * sizes
            - math.log(m) * ranks)


def oracle(anchor, design):
    """True subset R uses matched scores, ties broken by mask number."""
    m = anchor.shape[-1]
    z = criteria(anchor[:, :, 0] @ MASKS.T, MASKS.sum(1), rank(MASKS, design), m, 0)
    return MASKS[z.argmax(axis=1)]


def estimate_global(scores, penalty, native):
    n, _, m = scores.shape
    rows = np.arange(n)
    vals = np.zeros((n, 5), dtype=np.int32)
    masks = np.zeros((n, 5, 4), dtype=bool)
    guesses = np.zeros((n, 5, 4), dtype=np.int32)
    best = scores.max(axis=2)
    order = np.argsort(-best, axis=1, kind="stable")
    for size in (1, 2):
        masks[rows[:, None], size, order[:, :size]] = True
        vals[:, size] = (masks[:, size] * best).sum(1)
        guesses[:, size] = scores.argmax(2)
    # Every pair of different coordinates determines u,v for odd m.
    z = native.maxima(scores)
    vals[:, 3:] = z[:, :2]
    masks[:, 3:] = True
    masks[rows, 3, z[:, 4]] = False
    for size in (3, 4):
        code = z[:, size - 1]
        guesses[:, size] = true_shifts(np.column_stack((code % m, code // m)), m, "Global")
    sizes = np.arange(5)
    choice = criteria(vals, sizes, np.minimum(sizes, 2), m, penalty).argmax(1)
    return masks[rows, choice], guesses[rows, choice]


def estimate_split(scores, penalty):
    n, _, m = scores.shape
    mask = np.zeros((n, 4), bool)
    guesses = np.zeros((n, 4), dtype=np.int32)
    for j in (0, 2):
        pair = scores[:, j:j + 2]
        options = np.concatenate((pair, pair.sum(axis=1, keepdims=True)), axis=1)
        vals = np.column_stack((np.zeros(n), options.max(axis=2)))
        choice = criteria(vals, np.array([0, 1, 1, 2]), np.array([0, 1, 1, 1]), m, penalty).argmax(1)
        mask[:, j:j + 2] = MASKS[choice, :2]
        index = options.argmax(axis=2)[np.arange(n), np.maximum(choice - 1, 0)]
        guesses[:, j:j + 2] = index[:, None]
    return mask, guesses


def diagnostics(anchor, uv, design, native):
    m = anchor.shape[-1]
    actual = true_shifts(uv, m, design)
    scores = translate(anchor, actual)
    target = oracle(anchor, design)
    penalty = math.log(m)**0.25
    if design == "Global":
        chosen, guesses = estimate_global(scores, penalty, native)
    else:
        chosen, guesses = estimate_split(scores, penalty)
    wrong = (chosen & (guesses != actual)).sum(axis=1)
    exact = (target == chosen).all(axis=1) & (wrong == 0)
    return np.column_stack((target.sum(1), chosen.sum(1), wrong, exact)).astype(np.int8)
