"""P252. Collect the earlier regional period using the P139 metadata and range reader."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import mla_windows as source
from experiments.event_matches import possible
from experiments.fresh_fit import read, write
from experiments.mla_data import PRIOR, catalogue
from experiments.replay_identity import file_id


MONTHS = tuple(f"{y}{m:02d}" for y in (2014, 2015) for m in range(1, 13)
               if y == 2014 or m < 12)
ROOT = Path(".cache/earlier")
PUBLIC = Path("results/earlier")


@contextmanager
def dates():
    """Select months in a dedicated collection process. No fitting in this scope."""
    previous = source.MONTHS
    try:
        source.MONTHS = MONTHS
        yield
    finally:
        source.MONTHS = previous


def read_month(root, m):
    if m not in MONTHS:
        raise ValueError("Month outside the earlier period")
    path = source.path_of(root, m)
    with gzip.open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    df = pd.read_csv(path, usecols=list(source.FIELDS), dtype={k:str for k in source.CODES},
                     low_memory=False, keep_default_na=False, na_values=["", "nan"])
    rows, audit = source.identify(df, m)
    blocked = rows.source_latitude_deg.between(-60., 0.) & rows.source_longitude_deg.between(-85., -50.)
    return rows.loc[~blocked].copy(), dict(**audit, metadata=digest, protected=int(blocked.sum()))


def decontaminate(df, prior):
    events, rows = catalogue(df)
    exclude, wider = [np.zeros(len(events), bool) for _ in range(2)]
    tables = []
    for tag in PRIOR:
        path = prior/tag/"events.csv"
        used = pd.read_csv(path, usecols=["t", "lat", "lon"])
        close = np.unique(possible(events, used, 10., 100.)[0])
        broad = np.unique(possible(events, used, 60., 300.)[0])
        exclude[close] = True
        wider[broad] = True
        if len(np.setdiff1d(close, broad)):
            raise ArithmeticError("Inconsistent matching radii")
        tables.append(dict(catalogue=tag, active=len(used), file=file_id(path),
                           close=len(close), broad=len(broad)))
    audit = pd.DataFrame(tables)
    x = df.loc[~exclude[rows]].copy()
    x["strict"] = ~wider[rows[~exclude[rows]]]
    if not len(x):
        raise ValueError("No eligible observations")
    return x, audit, dict(candidates=len(events), common=int(exclude.sum()),
                          broad=int(wider.sum()))


def selected(root, prior):
    rows, audit = {}, {}
    for m in MONTHS:
        rows[m], audit[m] = read_month(root, m)
    all_rows, common, totals = decontaminate(pd.concat(rows.values(), ignore_index=True), prior)
    out = {}
    for m in MONTHS:
        z = all_rows.loc[all_rows.month == m].reset_index(drop=True)
        if not len(z):
            raise ValueError("No eligible arrivals in "+m)
        out[m] = z
        automatic = sum(int(((z.phase == name) & (z[f"trace_{name}_status"] == "automatic")).sum())
                        for name in source.PHASES)
        audit[m].update(selected=len(z), strict=int(z.strict.sum()), automatic=automatic,
                        sample=hashlib.sha256("".join(z.rank_key).encode()).hexdigest())
    return out, dict(months=audit, origins=totals, overlap=common.to_dict("records"))


def windows(root, m, rows, audit, offline):
    folder = root/"native"
    file, stamp = folder/(m+".npy"), folder/(m+".json")
    if not offline and not (file.is_file() and stamp.is_file()):
        source.native(rows, m, file)
        write(stamp, dict(**audit, file=file_id(file)))
    key = read(stamp)
    if key != dict(**audit, file=file_id(file)):
        raise ValueError("Previous bytes or cohort differ for "+m)
    x = np.load(file, mmap_mode="r")
    ok = source.valid(x)
    if len(x) != len(rows):
        raise ValueError("Incomplete native windows")
    print(m, len(x), int(ok.sum()), flush=True)
    return dict(**key, usable=int(ok.sum()))


def acquire(root, prior, public, workers, offline, record, metadata_only):
    if not 1 <= workers <= 6:
        raise ValueError("Use one to six workers")
    name = "selection.json" if metadata_only else "windows.json"
    expected = None if record else read(public/name)
    if record and (public/name).exists():
        raise FileExistsError("Choose a new manifest directory to record a different sample")
    with dates(), ThreadPoolExecutor(max_workers=workers) as pool:
        if not offline:
            list(pool.map(lambda m:source.acquire_meta(root, m), MONTHS))
        x, obj = selected(root, prior)
        if not metadata_only:
            if read(public/"selection.json") != obj:
                raise ValueError("Earlier input selection mismatch")
            (root/"native").mkdir(exist_ok=True, parents=True)
            def one(m):
                return windows(root, m, x[m], obj["months"][m], offline)
            obj["months"] = dict(zip(MONTHS, pool.map(one, MONTHS), strict=True))
    if record:
        public.mkdir(exist_ok=True, parents=True)
        write(public/name, obj)
    elif obj != expected:
        raise ValueError("Earlier input manifest mismatch")
    print(obj["origins"], sum(v["selected"] for v in obj["months"].values()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--prior", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=PUBLIC)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--record", action="store_true")
    p.add_argument("--metadata-only", action="store_true")
    a = p.parse_args()
    acquire(a.root, a.prior, a.dest, a.workers, a.offline, a.record, a.metadata_only)
