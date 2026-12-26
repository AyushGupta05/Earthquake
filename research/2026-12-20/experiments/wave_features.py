"""Prefix-only motion summaries and integrity checks for the waveform study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from experiments import fresh_files, spectral, weak_motion as motion
from experiments.prefix_check import provider
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id

FIELDS = ("velocity", "displacement", "difference")
LAGS = (1, 4, 12)
PAIRS = ((0, 1), (1, 2), (2, 3), (0, 3))
BLOCKS = ("rms", "crest", "purity", "volume", *(f"lag{t}" for t in LAGS))
NAMES = tuple(
    f"{field}_{suffix}" for field in FIELDS
    for suffix in [*(f"{key}_{i}" for key in BLOCKS for i in range(4)),
                   *(f"polar_{i}_{j}" for i, j in PAIRS), "peak", "before_peak"]
) + ("log_displacement_velocity", "log_difference_velocity")
ROOT = Path(".cache")
OUT = ROOT / "wave-study-26dec"


def motion_fields(x, acc):
    v = motion.velocity(x, acc)
    if v.shape[-1] not in (100, 300, 500):
        raise ValueError("Expected a 1, 3 or 5 second prefix")
    # Re-use the first available slope at the left boundary.
    dv = np.diff(v, axis=-1)
    return v, motion.detrend(motion.integrate(v)), np.concatenate((dv[..., :1], dv), axis=-1)


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def log_power(p):
    return 0.5 * np.log10(np.maximum(p, 1.e-16))


def block_stats(field, count, lags):
    """Per-block trace-normalized polarization and vector lag cosines."""
    n = len(field)
    b = field.reshape(n, 3, count, -1)
    energy = np.einsum("ncit,ncit->nit", b, b)
    block = energy.sum(axis=2)
    total = block.sum(axis=1)
    second = np.einsum("ncit,ndit->nicd", b, b)
    gram = ratio(second, block[:, :, None, None])
    purity = np.einsum("nicd,nicd->ni", gram, gram)
    # 27 det(G) is one for equal eigenvalues, zero for a rank-deficient block.
    p, q, r = (gram[..., i, i] for i in range(3))
    a, b12, c = gram[..., 0, 1], gram[..., 1, 2], gram[..., 0, 2]
    det = p*q*r + 2*a*b12*c - p*b12**2 - q*c**2 - r*a**2
    rms = log_power(ratio(block * count, total[:, None]))
    rms[total == 0] = 0.
    crests = log_power(ratio(energy.max(2) * energy.shape[2], block))
    crests[block == 0] = 0.
    stats = [rms, crests, purity, np.clip(27. * det, 0., 1.)]
    for lag in lags:
        before, after = b[..., :-lag], b[..., lag:]
        dot = np.einsum("ncit,ncit->ni", before, after)
        denom = np.sqrt(energy[..., :-lag].sum(2)) * np.sqrt(energy[..., lag:].sum(2))
        stats.append(np.clip(ratio(dot, denom), -1., 1.))
    return stats, gram, energy.reshape(n, -1), total


def shape(x, acc):
    """Gain and orthogonal-frame invariants, with explicit conventions for silence."""
    result, scales = [], []
    for field in motion_fields(x, acc):
        stats, gram, energy, total = block_stats(field, 4, LAGS)
        result.extend(stats)
        scales.append(total)
        for i, j in PAIRS:
            prod = np.einsum("ncd,ncd->n", gram[:, i], gram[:, j])
            result.append(ratio(prod, np.sqrt(stats[2][:, i] * stats[2][:, j])))
        # A smooth peak location avoids picking between tied maxima after rotation.
        weights = ratio(energy, energy.max(axis=1, keepdims=True))**4
        t = (np.arange(energy.shape[1]) + .5) / energy.shape[1]
        pos = ratio((weights * t).sum(1), weights.sum(1))
        before = np.clip((pos[:, None]-t) * len(t) + .5, 0., 1.)
        result.extend((pos, ratio((energy * before).sum(1), total)))
    for scale in scales[1:]:
        result.append(np.where(scales[0] > 0, log_power(ratio(scale, scales[0])), 0.))
    ans = np.column_stack(result).astype("f4")
    if ans.shape != (len(x), len(NAMES)) or not np.isfinite(ans).all():
        raise ArithmeticError("Invalid shape features")
    return ans


def prefix(read, ids, sec, factors):
    raw = read(ids, sec)
    if sec not in DURATIONS or raw.shape != (len(ids), 3, 100 * sec):
        raise ValueError("Prefix, channels or row count mismatch")
    return raw.astype(float) * factors[ids, :, None]


def sources(root, tag, study):
    manifest = json.loads(Path("results/fresh/inputs.json").read_text())
    files = fresh_files.inventory(root, [tag], manifest)
    if tag == "instance":
        key = "train_std_full.npy"
        expected = json.loads(Path("results/source_hashes.json").read_text())[key]
        if file_id(study.parent / key) != expected["sha256"]:
            raise ValueError("Incorrect INSTANCE normalization")
        files[key] = expected
    return files


def check_prefix(folder, j, rows, x, acc, cached):
    spec = np.load(folder / "spectra.npy", mmap_mode="r")
    np.testing.assert_array_equal(spectral.descriptors(x, DURATIONS[j]).astype("f4"), spec[rows, j])
    np.testing.assert_array_equal(motion.describe(x, acc[rows]).astype("f4"), cached[rows, j])


def path(out, tag, sec, kind="features"):
    if tag not in THRESHOLDS or sec not in DURATIONS or kind not in ("features", "tokens"):
        raise ValueError("Unknown waveform view")
    return out / kind / f"{tag}_{sec}.npy"


def implementation(tokens=False):
    paths = [Path(__file__), Path(motion.__file__), Path(spectral.__file__),
             Path(__file__).with_name("prefix_check.py")]
    if tokens:
        paths.append(Path(__file__).with_name("wave_tokens.py"))
    return {p.name: file_id(p) for p in paths}


def checked(p, dims, expected, names):
    info = json.loads(p.with_suffix(".json").read_text())
    arr = np.load(p, mmap_mode="r")
    if (info["stem"] != p.stem or info["inputs"] != expected or info["names"] != list(names)
            or info["shape"] != list(dims) or arr.shape != dims or arr.dtype != np.float32
            or info["checked"] != min(128, len(arr))
            or info.get("builder") != implementation(len(dims) == 3)
            or info["sha256"] != file_id(p)):
        raise ValueError(f"Inconsistent cached features for {p.name}")
    return arr, info["sha256"]


def build(root, tag, study, out, batch=1024, token_module=None):
    if batch <= 0:
        raise ValueError("Positive batch size required")
    clock = monotonic()
    files = sources(root, tag, study)
    folder = root / tag
    read = provider(folder, tag, study, False)
    with np.load(folder / "meta.npz") as z:
        factors = z["phys_factor"]
    with np.load(folder / "motion.npz") as z:
        cached, acc = z["x"], z["acc"]
        np.testing.assert_array_equal(z["seconds"], DURATIONS)
    n = len(acc)
    if factors.shape != (n, 3) or cached.shape != (n, 3, 22) or not np.isfinite(factors).all():
        raise ValueError("Unexpected motion inputs")
    check = np.linspace(0, n-1, min(n, 128), dtype=np.int64)
    for j, d in enumerate(DURATIONS):
        sec = int(d)
        if token_module is None:
            kind, names, op = "features", NAMES, shape
            dims = (n, len(names))
        else:
            kind, names, op = "tokens", token_module.NAMES, token_module.tokens
            dims = (n, sec*10, len(names))
        p = path(out, tag, sec, kind)
        p.parent.mkdir(parents=True, exist_ok=True)
        check_prefix(folder, j, check, prefix(read, check, sec, factors), acc, cached)
        sidecar = p.with_suffix(".json")
        if p.exists() or sidecar.exists():
            checked(p, dims, files, names)
            print("Verified", kind, tag, sec, flush=True)
            continue
        tmp = p.with_suffix(".partial.npy")
        if tmp.exists():
            raise FileExistsError(f"Inspect interrupted work at {tmp}")
        buf = np.lib.format.open_memmap(tmp, "w+", "f4", dims)
        for i in range(0, n, batch):
            ix = np.arange(i, min(i+batch, n))
            buf[i:i+len(ix)] = op(prefix(read, ix, sec, factors), acc[ix])
        buf.flush()
        np.testing.assert_array_equal(buf[check], op(prefix(read, check, sec, factors), acc[check]))
        del buf
        info = dict(stem=p.stem, shape=dims, checked=len(check), names=names, inputs=files,
                    sha256=file_id(tmp), builder=implementation(kind == "tokens"), numpy=np.__version__)
        tmp.rename(p)
        with sidecar.open("x") as f:
            json.dump(info, f, indent=2, sort_keys=True)
        print(kind, tag, sec, dims, round(monotonic()-clock, 2), info["sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--study", type=Path, default=Path("../../tailrisk"))
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--tokens", action="store_true")
    args = parser.parse_args()
    mod = None
    if args.tokens:
        from experiments import wave_tokens as mod
    for tag in args.tags:
        build(args.root, tag, args.study, args.out, args.batch, mod)


if __name__ == "__main__":
    main()
