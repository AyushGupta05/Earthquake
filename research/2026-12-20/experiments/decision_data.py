"""Source-pinned time and block splits. No test response is supplied to the fitters."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments.local_fit import digest_array
from experiments.replay_identity import file_id


RAW = Path(".cache/decision/raw")
SOURCES = {
    "turbine": ("551/gas+turbine+co+and+nox+emission+data+set",
                "55fdb1acc25f05bd9c77aac285c424e9154ffb0dbf1bbadb56b69a1142231295", 36733),
    "beijing": ("381/beijing+pm2+5+data",
                "40cdd29c24918e855133dce280ff59779bb0b5852898e05bafcf422a4cc0a175", 43824),
    "news": ("332/online+news+popularity",
             "dba2ae526f62ccef6f2f8efb53b0268319f4d0d2719bb98d88958cfe31d58a22", 39644),
    "metro": ("492/metro+interstate+traffic+volume",
              "b99aeabcbd6cc86f642da3a79d90883425798f58abd3b3302da2fa19dda73768", 48204),
}
STAGES = ("time", "shuffle")


def source(tag, root=RAW, fetch=False):
    slug, expected, _ = SOURCES[tag]
    path = root/(tag+".zip")
    if not path.is_file() and fetch:
        root.mkdir(parents=True, exist_ok=True)
        url = "https://archive.ics.uci.edu/static/public/"+slug+".zip"
        tmp = path.with_suffix(".part")
        with urlopen(url, timeout=90) as response:
            tmp.write_bytes(response.read(16_000_000))
        if file_id(tmp) != expected:
            raise ValueError(f"UCI archive changed for {tag}")
        tmp.replace(path)
    if file_id(path) != expected:
        raise ValueError(f"Unrecognized source for {tag}")
    return path


def frame(tag, root=RAW):
    with ZipFile(source(tag, root)) as z:
        if tag == "turbine":
            df = pd.concat([pd.read_csv(z.open(f"gt_{y}.csv")).assign(year=y)
                            for y in range(2011, 2016)], ignore_index=True)
        elif tag == "beijing":
            df = pd.read_csv(z.open("PRSA_data_2010.1.1-2014.12.31.csv"))
        elif tag == "metro":
            body = gzip.decompress(z.read("Metro_Interstate_Traffic_Volume.csv.gz"))
            df = pd.read_csv(BytesIO(body), keep_default_na=False)
        else:
            name = "OnlineNewsPopularity/OnlineNewsPopularity.csv"
            df = pd.read_csv(z.open(name), skipinitialspace=True)
    if len(df) != SOURCES[tag][2] or df.columns.duplicated().any():
        raise ValueError(f"Bad row count or header for {tag}")
    return df


def merge_groups(raw, role):
    """Number one-week blocks within each time period, keeping each day intact."""
    t = np.asarray(raw)
    if t.ndim != 1 or role.shape != t.shape or (np.diff(t) < 0).any():
        raise ValueError("Misordered days")
    if np.any((np.diff(t) == 0) & (np.diff(role) != 0)):
        raise ValueError("Day assigned to more than one role")
    pairs = np.column_stack((role, t))
    for k in range(3):
        mask = role == k
        pairs[mask, 1] = (t[mask]-t[mask].min())//7
    return np.unique(pairs, axis=0, return_inverse=True)[1].reshape(-1)


def by_year(years, final_fit, final_cal):
    return np.where(years <= final_fit, 0, np.where(years <= final_cal, 1, 2))


def calendar(time):
    out = pd.DataFrame({"month":time.dt.month, "day":time.dt.day,
                        "weekday":time.dt.weekday, "hour":time.dt.hour})
    for k, period in (("month", 12), ("weekday", 7), ("hour", 24)):
        angle = 2.*np.pi*out[k]/period
        out[k+"_sin"], out[k+"_cos"] = np.sin(angle), np.cos(angle)
    return out


def layout(tag, raw):
    """Rows keep source identifiers even after sorting, dropping and grouping."""
    if tag == "turbine":
        role = by_year(raw.year.to_numpy(), 2012, 2013)
        block = (raw.year-2011)*1000+raw.groupby("year").cumcount()//168
        x = raw.drop(columns=["CO", "NOX", "year"])
        return x, raw.CO, role, block.to_numpy()
    if tag == "news":
        df = raw.sort_values("timedelta", ascending=False, kind="stable").drop_duplicates("url")
        t = -df.timedelta.to_numpy(float)
        if not np.isfinite(t).all() or (t != np.floor(t)).any():
            raise ValueError("Expected whole publication days")
        days, ix = np.unique(t, return_inverse=True)
        role = np.searchsorted([int(.6*len(days)), int(.8*len(days))], ix, side="right")
        keep = [k for k in df if k not in ("url", "shares", "timedelta")
                and not k.startswith(("kw_", "self_reference_", "LDA_"))]
        return df[keep], df.shares, role, merge_groups(t.astype(int), role)
    if tag == "metro":
        df = raw.drop_duplicates("date_time").sort_values("date_time", kind="stable")
        time = pd.to_datetime(df.date_time, format="%Y-%m-%d %H:%M:%S")
        role = by_year(time.dt.year.to_numpy(), 2015, 2016)
        features = df[["holiday", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main"]]
        target = df.traffic_volume
    elif tag == "beijing":
        df = raw.dropna(subset=["pm2.5"]).sort_values(["year", "month", "day", "hour"])
        time = pd.to_datetime(df[["year", "month", "day", "hour"]])
        role = by_year(time.dt.year.to_numpy(), 2012, 2013)
        features = df[["DEWP", "TEMP", "PRES", "cbwd", "Iws", "Is", "Ir"]]
        target = df["pm2.5"]
    else:
        raise KeyError(tag)
    day = time.to_numpy("datetime64[D]").astype(int)
    x = pd.concat([features, calendar(time)], axis=1)
    return x, target, role, merge_groups(day, role)


def assignment(role, block, stage):
    if (role.ndim != 1 or block.shape != role.shape or stage not in STAGES
            or set(np.unique(role)) != {0, 1, 2}):
        raise ValueError("Missing chronological role")
    groups, codes = np.unique(block, return_inverse=True)
    owners = np.empty(len(groups), int)
    owners[codes] = role
    if not np.array_equal(owners[codes], role):
        raise ValueError("Block shared by roles")
    if stage == "time":
        return role.copy()
    order = np.random.default_rng(90241).permutation(len(groups))
    shuffled = np.empty_like(owners)
    shuffled[order] = np.repeat(np.arange(3), np.bincount(owners))
    return shuffled[codes]


def encode(frame, train):
    """Derive the imputation values and category vocabulary from fit rows only."""
    columns = []
    for name in frame:
        x = frame[name]
        if pd.api.types.is_numeric_dtype(x):
            values = x.to_numpy(float, copy=True)
            ok = np.isfinite(values)
            viable = train[ok[train]]
            if not viable.size:
                raise ValueError(f"No observations of {name} in fit data")
            values[~ok] = np.median(values[viable])
            columns.append(values)
        else:
            text = x.fillna("__missing__").astype(str).to_numpy()
            columns.extend(text == s for s in np.unique(text[train]))
    out = np.ascontiguousarray(np.column_stack(columns), dtype=np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite features")
    return out


@dataclass(frozen=True)
class Table:
    tag: str
    stage: str
    source_rows: np.ndarray
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    fit: np.ndarray
    cal: np.ndarray
    test: np.ndarray
    threshold: float

    def pins(self):
        result = dict(task=self.tag, stage=self.stage, archive=SOURCES[self.tag][1],
                      threshold=self.threshold, columns=self.x.shape[1],
                      features=digest_array(self.x), blocks=digest_array(self.groups))
        for key in ("fit", "cal", "test"):
            ids = getattr(self, key)
            result[key+"_n"] = len(ids)
            result[key+"_blocks"] = len(np.unique(self.groups[ids]))
            result[key+"_id"] = digest_array(self.source_rows[ids])
            if key != "test":
                result[key+"_labels"] = digest_array(self.y[ids])
        return result


def build(tag, stage, raw):
    features, target, role, blocks = layout(tag, raw)
    if not features.index.equals(target.index) or not features.index.is_unique:
        raise ValueError("Source record mismatch")
    y = target.to_numpy(float)
    codes = assignment(role, blocks, stage)
    tr, cal, te = (np.flatnonzero(codes == k) for k in range(3))
    if (len(y) != len(codes) or not np.isfinite(y).all()
            or np.unique(blocks[cal]).size < 3 or np.ptp(y[tr]) <= 0.):
        raise ValueError("Insufficient or invalid data")
    threshold = float(np.quantile(y[tr], .99, method="linear"))
    x = encode(features, tr)
    return Table(tag, stage, features.index.to_numpy(int), x, y, blocks, tr, cal, te, threshold)


def load(tag, stage, root=RAW):
    return build(tag, stage, frame(tag, root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for item in SOURCES:
        print(item, file_id(source(item, args.raw, args.download)))
