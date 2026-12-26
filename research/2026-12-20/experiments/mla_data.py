"""P140–141. Construct separate within-deadline inputs and chronological masks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from experiments.event_matches import possible
from experiments.mla_windows import MONTHS, ROOT, PINS, selection, valid, BOXES
from experiments.replay import DURATIONS
from experiments.replay_identity import file_id

PUBLIC = PINS.parent
BASENAMES = ("meta.npz",) + tuple("prefix%d.npy"%s for s in DURATIONS)
PRIOR = ("geofon","chile","stead","instance","cwa","ceed","verified/.cache/ceed")
SPLITS = ("training","calibration","primary","added","enlarged")


def resample(x, sec):
    """Clip to the native endpoint BEFORE any filtering. A new filter for each crop."""
    if sec not in DURATIONS or x.ndim!=3 or x.shape[1]!=3 or x.shape[2]<40*sec:
        raise ValueError("Invalid native prefix")
    a = x[:,::-1,:40*sec].astype(np.float64)
    return (1.e-9*resample_poly(a,5,2,axis=-1)).astype("f4")


def collect(root, pins):
    chunks, waves, n = [], [], 0
    for kind in ("windows","supplement"):
        extra = kind=="supplement"
        months = [m for m in MONTHS if not extra or m >= "202107"]
        expected = json.loads((pins/(kind+".json")).read_text())
        if set(expected)!=set(months):
            raise ValueError("Missing or unexpected months")
        for m in months:
            h,stats = selection(root,m,extra)
            path = root/kind/(m+".npy")
            x = np.load(path,allow_pickle=False)
            ok = valid(x)
            record = dict(**stats,usable=int(ok.sum()),file=file_id(path))
            if len(h)!=len(x) or expected[m]!=record:
                raise ValueError("Selection or window bytes changed for "+kind+" "+m)
            chunks.append(h.loc[ok])
            waves.append(x[ok])
            if not extra:
                n += int(ok.sum())
    h = pd.concat(chunks,ignore_index=True)
    if h.duplicated(["source_id","station_network_code","station_code"]).any():
        raise ValueError("Station-event duplicates")
    return h, np.concatenate(waves), n


def catalogue(h):
    origin = ["time","source_latitude_deg","source_longitude_deg","source_depth_km",
              "source_magnitude","source_magnitude_type"]
    group = h.groupby("source_id",sort=False)
    if group[origin].nunique(dropna=False).gt(1).to_numpy().any():
        raise ValueError("Inconsistent earthquake identifiers")
    events = group.agg(t=("time","first"),lat=("source_latitude_deg","first"),
                       lon=("source_longitude_deg","first"),mag=("source_magnitude","first"),
                       records=("source_magnitude","size"))
    index = events.index.get_indexer(h.source_id)
    if (index<0).any():
        raise ValueError("Unknown source")
    return events, index


def overlap(events, prior):
    rows = []
    for tag in PRIOR:
        path = prior/tag/"events.csv"
        a = pd.read_csv(path,usecols=["t","lat","lon"])
        hits, _ = possible(events,a,10.,100.)
        mask = np.zeros(len(a),bool)
        for south,north,west,east in BOXES:
            mask |= a.lat.between(south,north).to_numpy() & a.lon.between(west,east).to_numpy()
        cover = a.t.between(events.t.min()-10,events.t.max()+10).to_numpy()
        rows.append(dict(source="ceed_repaired" if "/" in tag else tag,events=len(a),
                         concurrent=int(cover.sum()),outside=int((cover&~mask).sum()),
                         matches=len(hits),file=file_id(path)))
    if any(r["matches"] for r in rows):
        raise ValueError("Potentially repeated prior events must be excluded")
    return rows


class Groups:
    """Disjoint sets, attaching the larger root to the smaller one."""
    def __init__(self, size):
        self.parent = np.arange(size)

    def find(self, i):
        while self.parent[i]!=i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def connect(self, labels):
        first = {}
        for i, label in enumerate(labels):
            self.link(i,first.setdefault(label,i))

    def link(self, i, j):
        a,b = self.find(i),self.find(j)
        self.parent[max(a,b)] = min(a,b)

    def values(self):
        return np.array([self.find(i) for i in range(len(self.parent))])


def linked(labels, event, prefixes, original=None):
    links = Groups(len(labels))
    links.connect(labels)
    if original is not None:
        links.connect(original)
    totals = {}
    for s,a in zip(DURATIONS,prefixes,strict=True):
        first, pairs = {}, set()
        for i, x in enumerate(a[:len(event)]):
            for j, buf in enumerate((x, x-x.mean(-1,keepdims=True))):
                key = (j,hashlib.sha256(buf.tobytes()).digest())
                other = first.setdefault(key,i)
                if i!=other:
                    pairs.add((other,i))
                    links.link(event[i],event[other])
        totals[str(s)] = len(pairs)
    return links.values(), totals


def groups(h, prefixes, n, cluster):
    """Lock primary groups first. A second partition retains every primary link."""
    e, ix = catalogue(h)
    base, i0 = catalogue(h.iloc[:n])
    if not (np.array_equal(i0,ix[:n]) and base.index.equals(e.index[:len(base)])):
        raise ValueError("Extension changed the primary source dictionary")
    first = cluster(base,.25)
    core, links = linked(first,i0,prefixes)
    whole = cluster(e,.25)
    expanded, extra = linked(whole,ix,prefixes,core)
    orig = np.r_[core[i0], np.full(len(h)-n,-1,int)]
    stats = dict(events=len(e),primary_events=len(base),primary_initial=len(np.unique(first)),
                 primary_sequences=len(np.unique(core)),expanded_initial=len(np.unique(whole)),
                 expanded_sequences=len(np.unique(expanded)),primary_links=links,all_links=extra)
    return ix, orig, expanded[ix], stats


def partition(month, seq, expanded, n):
    """Disjoint late supplement after removing bridges to used earlier groups."""
    if not (0<n<=len(month) and len(month)==len(seq)==len(expanded)):
        raise ValueError("Invalid role dimensions")
    period = np.searchsorted([202012,202106],month)
    if (period[n:]!=2).any() or (seq[:n]<0).any():
        raise ValueError("Earlier supplement or undefined primary grouping")
    latest = pd.Series(period[:n]).groupby(seq[:n]).transform("max").to_numpy()
    period[:n] = np.where(period[:n]==latest,period[:n],-1)
    period[n:] = 3
    overlap = np.isin(expanded,expanded[np.isin(period,[0,1])])
    bridge = overlap & (period==2)
    period[overlap & (period==3)] = -1
    return period, (period>=2) & ~bridge, bridge


def metadata(h, prefixes, n, cluster):
    event, seq, expanded, stats = groups(h,prefixes,n,cluster)
    month = h.month.to_numpy(int)
    period, enlarged, bridge = partition(month,seq,expanded,n)
    station = pd.factorize(pd.MultiIndex.from_frame(h[["station_network_code","station_code"]]),
                           sort=False)[0]
    net = h.trace_channel
    static = np.column_stack((net=="HH",net=="HN",h.station_elevation_m/1000.,
                              h.station_latitude_deg,h.station_longitude_deg)).astype("f4")
    epi = h.path_ep_distance_km.to_numpy(float)
    hyp = np.hypot(epi,h.source_depth_km.to_numpy(float)).astype("f4")
    if not np.isfinite(static).all() or not np.isfinite(hyp).all() or (station<0).any():
        raise ValueError("Invalid side information")
    stats.update(primary=n,extra=len(h)-n,bridge=int(bridge.sum()),
                 blocked_extra=int((period[n:]<0).sum()),blocked_early=int((period[:n]<0).sum()),
                 quiet_1s=int((np.ptp(prefixes[0],axis=2)==0).all(1).sum()))
    meta = dict(event=event,cluster=seq,expanded=expanded,station=station,period=period,
                enlarged=enlarged,month=month,mag=h.source_magnitude.to_numpy(float),
                typ=h.source_magnitude_type.to_numpy(str),phase=h.phase.to_numpy(str),
                hyp_km=hyp,epi_km=epi,static=static,family=net.to_numpy(str))
    return meta, stats


def counts(meta):
    records = []
    for k,label in enumerate(SPLITS):
        mask = meta["enlarged"] if k==4 else meta["period"]==k
        seq = meta["expanded"] if k>2 else meta["cluster"]
        for t in (None,5,6,7):
            z = mask if t is None else mask&(meta["mag"]>=t)
            def count(vec):
                return len(np.unique(vec[z]))
            records.append(dict(role=label,threshold=t or "all",rows=int(z.sum()),
                                events=count(meta["event"]),sequences=count(seq),
                                stations=count(meta["station"])))
    return records


def sources(pins):
    return {s:file_id(pins/(s+".json")) for s in ("windows","supplement")}


def verified(folder, pins=PUBLIC):
    data = json.loads((folder/"source.json").read_text())
    if (data["inputs"]!=sources(pins) or
            data["files"]!={k:file_id(folder/k) for k in BASENAMES}):
        raise ValueError("Unverified USGS inputs")
    return data


def run(root, prior, study, pins):
    sys.path.insert(0,str(study.resolve()))
    from prep_data import sequence_clusters
    import prep_data
    if Path(prep_data.__file__).resolve()!=(study/"prep_data.py").resolve():
        raise ValueError("Run the original grouping code")
    folder = root/"data"
    if (folder/"source.json").exists():
        verified(folder,pins)
        print("Existing input cache verified")
        return
    h, native, n = collect(root,pins)
    events,_ = catalogue(h)
    matches = overlap(events,prior)
    print("No matches to earlier origins",len(events),flush=True)
    folder.mkdir(parents=True,exist_ok=True)
    arrays = []
    for s in DURATIONS:
        tmp = folder/("prefix%d.npy"%s)
        a = np.lib.format.open_memmap(tmp,mode="w+",dtype="f4",
                                     shape=(len(h),3,100*s))
        for i in range(0,len(h),2048):
            a[i:i+2048] = resample(native[i:i+2048],s)
        if not np.isfinite(a).all():
            raise ValueError("Non-finite model inputs")
        a.flush()
        arrays.append(a)
    meta, stats = metadata(h,arrays,n,sequence_clusters)
    np.savez(folder/"meta.npz",**meta)
    sample = pd.DataFrame(counts(meta))
    print(sample.to_string(index=False))
    data = dict(protocol=140,inputs=sources(pins),stats=stats,
                files={k:file_id(folder/k) for k in BASENAMES},
                grouping=file_id(study/"prep_data.py"),prior=matches)
    pd.DataFrame(matches).to_csv(pins/"overlap.csv",index=False)
    sample.to_csv(pins/"sample.csv",index=False)
    encoded = json.dumps(data,sort_keys=True,indent=2)+"\n"
    (folder/"source.json").write_text(encoded)
    (pins/"source.json").write_text(encoded)
    verified(folder,pins)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study",type=Path)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--pins",type=Path,default=PUBLIC)
    p.add_argument("--prior",type=Path,default=Path(".cache"))
    a = p.parse_args()
    run(a.root,a.prior,a.study,a.pins)
