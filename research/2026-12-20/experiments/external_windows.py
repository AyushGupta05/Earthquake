"""P51. Sample held-out 2014-18 CEED windows for direct transport."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from experiments.pin_windows import digest
from experiments.prepare_ceed import BASE,index
from experiments.public_windows import fetch


YEARS = range(2014,2019)
SEED = {"nc":151000,"sc":251000}
COLUMNS = ["source_origin_time","source_latitude_deg","source_longitude_deg",
    "source_depth_km","source_magnitude","source_magnitude_type","trace_npts",
    "trace_sampling_rate_hz","trace_component_order","station_elevation_m","station_depth_km",
    "station_instrument","station_network_code","station_code","trace_unit","trace_p_status",
    "trace_p_arrival_sample","trace_p_time","trace_name"]
PINS = Path(__file__).resolve().parents[1]/"results/transport_pins.json"


def selection(df,region,year):
    if region not in SEED or year not in YEARS or not df.trace_name.is_unique:
        raise ValueError("Unrecognized region, year or repeated name")
    keep = ((df.trace_sampling_rate_hz==100)&(df.trace_component_order=="ENZ")&
            (df.trace_p_status=="manual")&df.trace_unit.isin(["1e-6m/s","1e-6m/s**2"])&
            (df.trace_npts==12000)&df.trace_p_arrival_sample.between(0,11500)&
            df.source_magnitude.between(-.5,9.5))
    a = df.loc[keep].copy().reset_index(drop=True)
    a["source_id"] = a.trace_name.str.split("/",n=1).str[0]
    a["year"],a["region"] = year,region
    if (not len(a) or a.trace_name.isna().any() or a.source_id.isna().any()
            or (a.groupby("source_id").source_magnitude.nunique()!=1).any()):
        raise ValueError("Missing eligible rows or inconsistent labels")
    low = np.flatnonzero(a.source_magnitude<4.)
    count = min(len(low),8192)
    rng = np.random.default_rng(SEED[region]+year)
    selected = np.ones(len(a),bool)
    selected[low] = False
    selected[rng.choice(low,count,replace=False)] = True
    out = a[selected].copy().reset_index(drop=True)
    out["weight"] = np.where(out.source_magnitude<4.,len(low)/max(count,1),1.)
    if not np.isclose(out.weight.sum(),len(a)):
        raise ArithmeticError("Incorrect survey mass")
    return out,dict(eligible=len(a),eligible_low=len(low),rows=len(df),sample=len(out),
              high4=int((out.source_magnitude>=4).sum()),high5=int((out.source_magnitude>=5).sum()))


def read(path,region,year):
    raw = pd.read_csv(path,usecols=COLUMNS,low_memory=False)
    frame,stats = selection(raw,region,year)
    ids = "\n".join(frame.trace_name).encode("ascii")
    stats.update(region=region,year=year,file=path.name,
                 metadata_sha256=sha256(path.read_bytes()).hexdigest(),
                 sample_sha256=sha256(ids).hexdigest())
    return frame,stats


def metadata_file(root,region,year):
    name = f"metadata{region}{year}.csv"
    path = root/name
    if not path.exists():
        tmp = path.with_suffix(".part")
        with requests.get(BASE+name,stream=True,timeout=(10,60)) as r:
            r.raise_for_status()
            with tmp.open("wb") as out:
                for data in r.iter_content(1<<20):
                    out.write(data)
        read(tmp,region,year)
        tmp.replace(path)
    return path


def inspect(root,region,year,pin):
    name = region+str(year)
    frame,stats = read(root/f"metadata{name}.csv",region,year)
    directory = root/name
    data = np.load(directory/"raw5.npy",mmap_mode="r")
    info = json.loads((directory/"raw5.json").read_text())
    if (len(frame)!=info["completed"] or data.shape!=(len(frame),3,500) or
       data.dtype!=np.dtype("<f4") or info["sample_sha256"]!=stats["sample_sha256"] or
       info["metadata_sha256"]!=stats["metadata_sha256"]):
        raise ValueError("Misaligned transfer frames")
    valid = np.isfinite(data).all((1,2))&(np.max(abs(data[:,2]),axis=1)>0.)
    stats.update(kept=int(valid.sum()),kept4=int((valid&(frame.source_magnitude>=4)).sum()),
                 kept5=int((valid&(frame.source_magnitude>=5)).sum()),content=digest(data))
    if pin is not None and pin!=stats:
        raise ValueError("External window digests changed in "+name)
    return frame,valid,data,stats


def acquire(root,region,year):
    name = region+str(year)
    directory = root/name
    directory.mkdir(exist_ok=True,parents=True)
    frame,stats = read(metadata_file(root,region,year),region,year)
    print("Selected",name,stats,flush=True)
    pins = json.loads(PINS.read_text()) if PINS.exists() else None
    pin = pins[name] if pins is not None else None
    if pin is not None and any(pin[k]!=v for k,v in stats.items()):
        raise ValueError("Unexpected metadata or selected rows")
    url = BASE+f"waveforms{name}.hdf5"
    offsets = index(url,directory,frame,1)
    starts = offsets+4*frame.trace_p_arrival_sample.round().to_numpy("i8")
    if len(np.unique(offsets))!=len(frame) or (offsets<0).any():
        raise ValueError("Offsets must be distinct and nonnegative")
    stamp = dict(**stats,offsets=sha256(starts.tobytes()).hexdigest(),url=url)
    path,log = directory/"raw5.npy",directory/"raw5.json"
    n = len(starts)
    count = 0
    if log.exists():
        prior = json.loads(log.read_text())
        count = prior.pop("completed")
        if (prior!=stamp or not path.exists() or not isinstance(count,int) or not 0<=count<=n):
            raise ValueError("Transfer download signature mismatch")
    x = np.lib.format.open_memmap(path,"r+" if count else "w+","<f4",(n,3,500))
    if x.shape!=(n,3,500) or x.dtype!=np.dtype("<f4"):
        raise ValueError("Incorrect transfer window layout")
    order = np.argsort(starts,kind="stable")
    for pos in range(count,n,64):
        ids = order[pos:pos+64]
        address = (starts[ids,None]+48000*np.arange(3)).ravel()
        spans = [(int(a),int(a)+2000) for a in address]
        blocks = fetch(url,spans)
        x[ids] = np.frombuffer(b"".join(blocks[s] for s in spans),dtype="<f4").reshape(-1,3,500)
        stop = pos+len(ids)
        if stop==n or stop//1024>pos//1024:
            x.flush()
            tmp = log.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(**stamp,completed=stop)))
            tmp.replace(log)
            print(name,stop,"/",n,flush=True)
    return inspect(root,region,year,pin)[3]


def main(a):
    if a.record and PINS.exists():
        raise ValueError("Already pinned")
    if a.record and (a.year or a.region):
        raise ValueError("Pin only a complete run")
    if a.offline and not (PINS.exists() or a.record):
        raise ValueError("An offline verification needs recorded digests")
    pins = json.loads(PINS.read_text()) if PINS.exists() else {}
    out = {}
    for year in YEARS:
        if a.year and a.year!=year:
            continue
        for region in SEED:
            if a.region and a.region!=region:
                continue
            key = region+str(year)
            if a.offline:
                pin = None if a.record else pins[key]
                stats = inspect(a.root,region,year,pin)[3]
            else:
                stats = acquire(a.root,region,year)
            print(key,"verified",stats,flush=True)
            out[key] = stats
    if a.record:
        with PINS.open("x") as f:
            json.dump(out,f,indent=2)
            f.write("\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/transfer_ceed"))
    p.add_argument("--record",action="store_true")
    p.add_argument("--offline",action="store_true")
    p.add_argument("--year",type=int,choices=YEARS)
    p.add_argument("--region",choices=tuple(SEED))
    main(p.parse_args())
