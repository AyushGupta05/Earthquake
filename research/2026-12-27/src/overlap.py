"""Post-analysis diagnostic, reusing the original trials with no new outcomes."""

import argparse
import ctypes as ct
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import softmax

import links as L
from analyze import write


class Marginals:
    def __init__(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "marginals.so"
            subprocess.run([
                os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-ffp-contract=off",
                "-fPIC", "-shared", str(Path(__file__).with_name("marginals.cpp")), "-o", str(lib)
            ], check=True)
            self.dll = ct.CDLL(str(lib))
        ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
        self.dll.marginal_sums.argtypes = (ct.c_int32, ct.c_int32, ptr, ptr)
        self.dll.marginal_sums.restype = None

    def posterior(self, anchor, design):
        n, _, m = anchor.shape
        z = anchor * math.atanh(math.sqrt(math.log(m) / m))
        if design == "Split":
            pair = z.reshape(n, 2, 2, m).sum(axis=2)
            return np.repeat(softmax(pair, axis=2), 2, axis=1)
        if design != "Global":
            raise ValueError(design)
        buf = L.Native.doubled(np.exp(z - z.max(axis=2, keepdims=True)))
        out = np.zeros_like(buf)
        self.dll.marginal_sums(n, m, buf, out)
        totals = out[:, :, :m] + out[:, :, m:]
        mass = totals.sum(axis=2, keepdims=True)
        if np.min(mass) < 1e-180 or not np.all(np.abs(mass / mass[:, :1] - 1) <= 2e-11):
            raise ArithmeticError("marginals have inconsistent normalizers")
        return totals / mass


def describe(posterior):
    # For distinct shifts of a block the number of common rows is zero.
    c = (posterior**2).sum(axis=2)
    values = (c, np.sqrt(c) - c, c < .1, (.1 <= c) & (c <= .9),
              c > .9, posterior.max(axis=2))
    return np.stack(values, axis=2).mean(axis=1)


def reconstruct(cache, j, m, n, native, tool):
    name, _, a = L.POINTS[j]
    rng, aux = L.streams(m, j)
    with np.load(cache / f"{name}-{m}.npz", allow_pickle=False) as z:
        original = z["diagnostics"]
    stats = np.empty((n, 2, 6))
    for start in range(0, n, L.BATCH):
        stop = min(n, start + L.BATCH)
        sl = slice(start, stop)
        # Consume the exact original draws and discard the downstream scores.
        anchor = L.generate(rng, stop - start, m, a)[0]
        uv = aux.integers(0, m, (stop - start, 2))
        for k, design in enumerate(L.DESIGNS):
            if not np.array_equal(L.diagnostics(anchor, uv, design, native), original[sl, k]):
                raise ValueError("diagnostic mismatch on trial replay")
            stats[sl, k] = describe(tool.posterior(anchor, design))
    for k, design in enumerate(L.DESIGNS):
        result = dict(point=name, m=m, trials=n, design=design)
        for key, values in zip(("C", "gap", "low", "middle", "high", "modal_accuracy"), stats[:, k].T):
            result[key] = values.mean()
            result[key + "_se"] = values.std(ddof=1) / math.sqrt(n)
        yield result


def run(cache, output):
    native, tool = L.Native(), Marginals()
    records = []
    for m, n in L.SIZES.items():
        for j, (label, _, _) in enumerate(L.POINTS):
            records.extend(reconstruct(cache, j, m, n, native, tool))
            print("matched", label, m, n, flush=True)
    output.mkdir(exist_ok=True, parents=True)
    write(output / "overlap.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.output)
