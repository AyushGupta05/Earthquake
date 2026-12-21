"""P142. Add previously omitted early observations to the chronological study."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

from experiments.mla_data import (BASENAMES, DURATIONS, PUBLIC, catalogue, counts, metadata,
                                  overlap, resample, sources, verified)
from experiments.mla_windows import MONTHS, ROOT, acquire, selection, valid
from experiments.replay_identity import file_id

EXTRA = PUBLIC/"uncapped"
MODEL = Path(".cache/mla_all")


def remaining(raw,base,pins,workers,record=False,offline=False):
    """The late windows already have fingerprints. Never revise those in the supplement."""
    windows, extra = pins/"windows.json",pins/"supplement.json"
    pins.mkdir(parents=True,exist_ok=True)
    late = json.loads((base/"supplement.json").read_text())
    if set(late)!={m for m in MONTHS if m>="202107"}:
        raise ValueError("Missing late observations")
    if record:
        if windows.exists() or extra.exists():
            raise ValueError("A previous manifest exists")
        expected = late
    else:
        expected = json.loads(extra.read_text())
        if (file_id(windows)!=file_id(base/"windows.json") or set(expected)!=set(MONTHS)
                or any(expected[m]!=r for m,r in late.items())):
            raise ValueError("Earlier sample or supplement changed")

    def get(m):
        return acquire(raw,m,expected.get(m),offline or m in late,True)

    with ThreadPoolExecutor(workers) as ex:
        entries = dict(zip(MONTHS,ex.map(get,MONTHS),strict=True))
    if record:
        shutil.copyfile(base/"windows.json",windows)
        with extra.open("x") as f:
            json.dump(entries,f,sort_keys=True,indent=2)
            f.write("\n")


def blocks(raw,pins):
    for label in ("windows","supplement"):
        saved = json.loads((pins/(label+".json")).read_text())
        if set(saved)!=set(MONTHS):
            raise ValueError("A month is missing")
        for m in MONTHS:
            frame,info = selection(raw,m,label=="supplement")
            p = raw/label/(m+".npy")
            x = np.load(p,mmap_mode="r")
            ok = valid(x)
            if (len(frame)!=len(x) or
                    saved[m]!=dict(**info,usable=int(ok.sum()),file=file_id(p))):
                raise ValueError("Window mismatch")
            yield frame.loc[ok],x[ok]


def all_data(raw,root,prior,study,pins,base=PUBLIC):
    sys.path.insert(0,str(study.resolve()))
    import prep_data
    if Path(prep_data.__file__).resolve()!=(study/"prep_data.py").resolve():
        raise ValueError("Unexpected clustering implementation")
    if file_id(pins/"windows.json")!=file_id(base/"windows.json"):
        raise ValueError("Earlier capped selection changed")
    summary = json.loads((pins/"supplement.json").read_text())
    late = json.loads((base/"supplement.json").read_text())
    if any(summary[m]!=v for m,v in late.items()):
        raise ValueError("Late sample changed")
    folder = root/"data"
    if (folder/"source.json").exists():
        info = verified(folder,pins)
        if info["builder"]!=file_id(Path(__file__)):
            raise ValueError("Uncapped builder changed")
        print("Full regional cache verified")
        return
    folder.mkdir(parents=True,exist_ok=True)
    selected = json.loads((pins/"windows.json").read_text())
    total = sum(d["usable"] for source in (selected,summary) for d in source.values())
    if total<1:
        raise ValueError("Missing usable sample")
    arr = [np.lib.format.open_memmap(folder/f"prefix{s}.npy",mode="w+",dtype="f4",
                                    shape=(total,3,100*s)) for s in DURATIONS]
    frames = []
    pos = 0
    for frame,x in blocks(raw,pins):
        frames.append(frame)
        for a,s in zip(arr,DURATIONS,strict=True):
            a[pos:pos+len(frame)] = resample(x,s)
        pos += len(frame)
    for a in arr:
        a.flush()
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite resampled inputs")
    h = pd.concat(frames,ignore_index=True)
    if (pos!=total or len(h)!=total or
            h.duplicated(["source_id","station_network_code","station_code"]).any() or
            h.duplicated(["month","trace_name"]).any()):
        raise ValueError("Duplicate or incomplete set")
    for m,g in h.groupby("month"):
        if (selected[m]["eligible"]!=summary[m]["eligible"] or
                selected[m]["selected"]+summary[m]["selected"]!=selected[m]["eligible"] or
                selected[m]["usable"]+summary[m]["usable"]!=len(g)):
            raise ValueError("Uncapped selection differs from the eligible list")
    events,_ = catalogue(h)
    matches = overlap(events,prior)
    meta,stats = metadata(h,arr,total,prep_data.sequence_clusters)
    if (not np.array_equal(meta["enlarged"],meta["period"]==2)
            or not np.array_equal(meta["cluster"],meta["expanded"])):
        raise AssertionError("There is only one uncapped set")
    np.savez(folder/"meta.npz",**meta)
    sample = pd.DataFrame(counts(meta))
    sample = sample[~sample.role.isin(["added","enlarged"])]
    print(sample.to_string(index=False))
    info = dict(protocol=142,inputs=sources(pins),stats=stats,builder=file_id(Path(__file__)),
                files={k:file_id(folder/k) for k in BASENAMES},
                grouping=file_id(study/"prep_data.py"),prior=matches)
    pd.DataFrame(matches).to_csv(pins/"overlap.csv",index=False)
    sample.to_csv(pins/"sample.csv",index=False)
    encoded = json.dumps(info,sort_keys=True,indent=2)+"\n"
    (folder/"source.json").write_text(encoded)
    (pins/"source.json").write_text(encoded)
    verified(folder,pins)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("obtain","verify","build"))
    p.add_argument("--raw",type=Path,default=ROOT)
    p.add_argument("--root",type=Path,default=MODEL)
    p.add_argument("--study",type=Path)
    p.add_argument("--pins",type=Path,default=EXTRA)
    p.add_argument("--base",type=Path,default=PUBLIC)
    p.add_argument("--prior",type=Path,default=Path(".cache"))
    p.add_argument("--workers",type=int,choices=range(1,5),default=2)
    p.add_argument("--offline",action="store_true")
    p.add_argument("--record",action="store_true")
    args = p.parse_args()
    if args.mode=="build":
        if args.study is None or args.record:
            p.error("Use an existing full manifest and provide the original study")
        all_data(args.raw,args.root,args.prior,args.study,args.pins,args.base)
    else:
        if args.mode=="verify" and args.record:
            p.error("Cannot replace a manifest during verification")
        remaining(args.raw,args.base,args.pins,args.workers,args.record,
                  args.offline or args.mode=="verify")
