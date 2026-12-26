"""P168. Independent regression panel from the public OpenML-CTR23 collection."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.ird_split import read, split, indices, REPEATS


SOURCE_DIGEST = "439fc4ba7790d21e7680a3a761d3838728a3d0c5ce2b650ca1a80444bae5fff7"
MANIFEST = Path("results/ctr_sources.csv")
ROOT = Path(".cache/ctr23")
INDEX = Path("results/ctr_index.csv")
LIMIT = 4096


def checked_sources():
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != SOURCE_DIGEST:
        raise ValueError("Wrong version of OpenML input roles")
    sources = pd.read_csv(MANIFEST, keep_default_na=False)
    use = sources[sources.selected == 1]
    if len(sources) != 35 or len(use) != 25 or use.family.nunique() != 20:
        raise ValueError("Expected 25 problems in 20 families")
    return use


def check_file(path, record):
    if (path.stat().st_size != record.bytes
            or hashlib.sha256(path.read_bytes()).hexdigest() != record.sha256):
        raise ValueError(f"Parquet version changed for {record.dataset}")


def fetch(root, record, retrieve):
    number = int(record.source)
    path = root / f"{number}.pq"
    if retrieve and not path.exists():
        tmp = path.with_suffix(".part")
        url = f"https://data.openml.org/datasets/{number//10000:04d}/{number}/dataset_{number}.pq"
        subprocess.run(["curl", "-fsSL", "--proto", "=https", "--max-time", "120",
                        "--retry", "3", url, "-o", str(tmp)], check=True)
        check_file(tmp, record)
        tmp.replace(path)
        time.sleep(1.)
    check_file(path, record)
    return pd.read_parquet(path)


def predictors(d):
    """Use no target information. Preserve distinctions between missing and zero."""
    parts = []
    for name, column in d.items():
        if pd.api.types.is_numeric_dtype(column.dtype):
            values = column.to_numpy(dtype=np.float32, na_value=np.nan)
            missing = np.isnan(values)
            if missing.any():
                parts.append(missing[:, None].astype(np.float32))
                values = np.where(missing, 0., values)
            parts.append(values[:, None])
        else:
            dummy = pd.get_dummies(column, dtype=np.float32)
            # Remove unobserved levels, which can remain in Parquet dictionaries.
            parts.append(dummy.loc[:, dummy.any(axis=0)].to_numpy())
            if column.isna().any():
                parts.append(column.isna().to_numpy(dtype=np.float32)[:, None])
    result = np.column_stack(parts)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite predictors")
    return result


def transform(data, record):
    n = len(data)
    if not data.columns.is_unique:
        raise ValueError("Duplicate input column names")
    if record.source == 44976:
        data = data.drop_duplicates(keep="first")
    remaining = len(data)
    if remaining > LIMIT:
        gen = np.random.default_rng([168, int(record.source)])
        data = data.iloc[np.sort(gen.choice(remaining, LIMIT, replace=False))]
    ignore = record.ignore.split("|") if record.ignore else []
    features = data.drop(columns=[record.target] + ignore)
    if record.source == 44975 and set(features) != {f"{key}{i}" for key in "xy" for i in range(1, 17)}:
        raise ValueError("Use coordinates alone for wave energy")
    x = predictors(features)
    y = data[record.target].to_numpy(float)
    if (not np.isfinite(y).all() or np.ptp(y) == 0.
            or np.any(np.all(x == y[:, None].astype("f4"), axis=0))):
        raise ValueError("Invalid or copied target")
    result = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
    result.insert(0, "target", y)
    return result, n - remaining


def data_summary(record, raw, removed, table, path):
    x = table.iloc[:, 1:].to_numpy("f4")
    y = table.iloc[:, 0].to_numpy(float)
    sizes = []
    for seed in REPEATS:
        folds, group = split(x, seed)
        for k in range(5):
            train, cal, test = indices(folds, k)
            if np.ptp(y[train]) == 0.:
                raise ValueError("Constant fitted target")
            if len(np.unique(folds)) != 5 or sum(
                len(np.unique(group[i])) for i in (train, cal, test)
            ) != len(np.unique(group)):
                raise ValueError("Split leaked identical predictors")
            sizes.append(len(np.unique(group[cal])))
    return dict(source=record.source, dataset=record.dataset, family=record.family,
                original=len(raw), removed=removed, rows=len(y), groups=len(np.unique(group)),
                features=x.shape[1], cal_min=min(sizes), cal_max=max(sizes),
                input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def prepare(root, retrieve=False):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in checked_sources().itertuples():
        raw = fetch(root, record, retrieve)
        frame, removed = transform(raw, record)
        path = root / (record.dataset + ".csv")
        frame.to_csv(path, index=False, float_format="%.17g")
        table = read(root, record.dataset)
        np.testing.assert_allclose(table.iloc[:, 0], frame.iloc[:, 0], rtol=1.e-12, atol=1.e-15)
        np.testing.assert_array_equal(table.iloc[:, 1:].to_numpy("f4"), frame.iloc[:, 1:].to_numpy("f4"))
        rows.append(data_summary(record, raw, removed, table, path))
    return pd.DataFrame(rows)


def roster(root):
    rows = pd.read_csv(INDEX)
    keys = ["source", "dataset", "family"]
    pd.testing.assert_frame_equal(rows[keys], checked_sources()[keys].reset_index(drop=True))
    for r in rows.itertuples():
        digest = hashlib.sha256((root / (r.dataset + ".csv")).read_bytes()).hexdigest()
        if digest != r.input_sha256:
            raise ValueError(f"Rebuild the pinned table for {r.dataset}")
    return list(rows.itertuples())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "fit"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        rows = prepare(args.root, args.download)
        if INDEX.is_file():
            pd.testing.assert_frame_equal(rows, pd.read_csv(INDEX))
        else:
            rows.to_csv(INDEX, index=False)
        print(rows.drop(columns="input_sha256").to_string(index=False))
    else:
        from experiments.ird_fit import prepare as train
        with threadpool_limits(1):
            for row in roster(args.root):
                train(row.dataset, args.root)


if __name__ == "__main__":
    main()
