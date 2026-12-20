"""P52. Reconstitute CEED station IDs, survey weights and evaluation-only groups."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments import prepare_ceed as source
from experiments.ceed_origins import read
from experiments.event_matches import CUT, origins, possible
from experiments.external_windows import inspect, PINS, SEED, YEARS
from experiments.overlap import hash_prefixes, secs
from experiments.pin_windows import expected, verify


def static(df):
    if not df.trace_unit.isin(["1e-6m/s","1e-6m/s**2"]).all():
        raise ValueError("Unexpected signal units")
    return np.column_stack([df.trace_unit.eq("1e-6m/s**2"),df.station_elevation_m.fillna(0)/1000.,
            df.station_depth_km.fillna(0)]+[df.station_instrument.eq(h) for h in source.KINDS]).astype("f4")


def names(df):
    key = df.station_network_code+"."+df.station_code
    if key.isna().any():
        raise ValueError("Missing network or station ID")
    return key


def vocabulary(folder):
    """Never assign fresh offsets by independently sorting the deployment site list."""
    blocks = []
    for year in source.YEARS:
        tile = folder/str(year)
        df = source.read_year(folder,year)
        data = np.load(tile/"raw5.npy",mmap_mode="r")
        with np.load(tile/"lookup.npz") as z:
            np.testing.assert_array_equal(z["names"],df.trace_name.to_numpy(str))
        verify(data,expected(json.loads((tile/"raw5.json").read_text())["sig"]))
        keep = np.isfinite(data).all((1,2))&(np.max(abs(data[:,2]),axis=1)>0.)
        blocks.append(df.loc[keep])
    frame = pd.concat(blocks,ignore_index=True)
    sites,ids = np.unique(names(frame),return_inverse=True)
    with np.load(folder/"meta.npz") as z:
        for k,v in dict(station=ids,static=static(frame),family=frame.station_instrument.to_numpy(str),
                        year=frame.year,mag=frame.source_magnitude.to_numpy("f4")).items():
            np.testing.assert_array_equal(z[k],v)
    return {k:i for i,k in enumerate(sites)}


def event_census(folder,code):
    """Define uncertainty groups before the low-magnitude sampling."""
    parts = []
    cols = ["trace_name","source_origin_time","source_latitude_deg","source_longitude_deg",
            "source_magnitude","trace_sampling_rate_hz","trace_component_order","trace_p_status",
            "trace_unit","trace_npts","trace_p_arrival_sample"]
    for year in YEARS:
        df = pd.read_csv(folder/f"metadata{code}{year}.csv",usecols=cols,low_memory=False)
        keep = ((df.trace_sampling_rate_hz==100)&(df.trace_component_order=="ENZ")&
                (df.trace_p_status=="manual")&df.trace_unit.isin(["1e-6m/s","1e-6m/s**2"])&
                (df.trace_npts==12000)&df.trace_p_arrival_sample.between(0,11500)&
                df.source_magnitude.between(-.5,9.5))
        a = df[keep]
        names = a.trace_name.str.split("/",n=1).str[0]
        loc = read(folder.parent,code+str(year)).loc[names]
        np.testing.assert_allclose(loc.magnitude,a.source_magnitude,atol=1.e-5,rtol=0.)
        parts.append(pd.DataFrame(dict(name=names,t=secs(a.source_origin_time),
              mag=a.source_magnitude,lat=loc.latitude.to_numpy(),lon=loc.longitude.to_numpy())))
    data = pd.concat(parts,ignore_index=True)
    if data.isna().any().any() or (data.groupby("name").nunique()>1).any().any():
        raise ValueError("Inconsistent events in the metadata census")
    return data.drop_duplicates("name").reset_index(drop=True)


def signature(folder):
    h = sha256()
    for path in (folder/"meta.npz",folder/"wave.npy"):
        with path.open("rb") as f:
            for b in iter(lambda:f.read(1<<20),b""):
                h.update(b)
    return h.hexdigest()


def assemble(root,dest,study):
    sys.path.insert(0,str(study.resolve()))
    from prep_data import sequence_clusters
    folder = root/"transfer_ceed"
    pins = json.loads(PINS.read_text())
    book = vocabulary(root/"ceed")
    frames = {r:event_census(folder,r) for r in SEED}
    shared = {r:np.zeros(len(v),bool) for r,v in frames.items()}
    matches = {}
    for key in list(CUT)+list(SEED):
        b = frames[key] if key in SEED else origins(key,root/"verified"/".cache")
        for r,a in frames.items():
            if key==r:
                continue
            i,j = possible(a,b,5.,50.)
            u = np.zeros(len(a),bool)
            u[i] = True
            shared[r] |= u
            matches[r,key] = u
    src = np.load(root/"ceed/prefix.npy",mmap_mode="r")
    reference,_ = hash_prefixes(src,np.arange(len(src)),np.full(len(src),100))
    rows,check = [],[]
    for code,e in frames.items():
        population = sequence_clusters(e,.25)
        path = folder/code
        path.mkdir(exist_ok=True)
        parts,waves = [],[]
        for y in YEARS:
            f,keep,x,_ = inspect(folder,code,y,pins[code+str(y)])
            parts.append(f[keep])
            waves.append(x[keep]*1.e-6)
        frame = pd.concat(parts,ignore_index=True)
        if not frame.trace_name.is_unique:
            raise ValueError("Repeated trace")
        raw = np.concatenate(waves)
        del waves
        event = e.set_index("name").index.get_indexer(frame.source_id)
        if (event<0).any():
            raise ValueError("Unknown deployment earthquake")
        y = frame.source_magnitude.to_numpy("f4")
        np.testing.assert_array_equal(y,e.mag.to_numpy("f4")[event])
        for t in (4,5):
            np.testing.assert_array_equal(y>=t,frame.source_magnitude>=t)
        order = np.arange(len(frame))
        h,zero = hash_prefixes(raw,order,np.full(len(frame),100))
        identical = np.column_stack([np.isin(h[:,j],reference[:,j]) for j in range(3)])
        lag = secs(frame.trace_p_time)-e.t.to_numpy()[event]
        site = names(frame).map(book).fillna(-1).to_numpy(int)
        for (r,other),mask in matches.items():
            if r!=code:
                continue
            use = mask[event]
            check.append(dict(region=code,other=other,census_events=int(mask.sum()),
              events=len(np.unique(event[use])),records=use.sum(),high_records=(use&(y>=5)).sum(),
              high_events=len(np.unique(event[use&(y>=5)]))))
        data = dict(static=static(frame),station=site,family=frame.station_instrument.to_numpy(str),
                    year=frame.year.to_numpy(int),event=event,cluster=population[event],mag=y,
                    weight=frame.weight.to_numpy(float),shared=shared[code][event],identical=identical,
                    lag=lag,zero=zero)
        np.save(path/"wave.npy",raw)
        np.savez(path/"meta.npz",**data)
        sig = signature(path)
        for year in [0,*YEARS]:
            sel = np.ones(len(y),bool) if year==0 else data["year"]==year
            for threshold in (0,4,5):
                m = sel&(y>=threshold if threshold else True)
                rows.append(dict(region=code,year=year,threshold=threshold,n=m.sum(),
                      events=len(np.unique(event[m])),sequences=len(np.unique(population[event[m]])),
                      total_weight=data["weight"][m].sum(),site_id_unknown=(site[m]<0).sum(),
                      overlap=identical[m].any(1).sum(),zero=zero[m].any(1).sum(),
                      other_origins=data["shared"][m].sum(),lag_bad=(lag[m]<=0.).sum(),sha256=sig))
        print(code,len(y),len(np.unique(event)),len(np.unique(population[event])),flush=True)
    pd.DataFrame(check).to_csv(dest/"transfer_origins.csv",index=False)
    pd.DataFrame(rows).to_csv(dest/"transfer_inputs.csv",index=False)


def h5check(root,dest):
    import h5py
    from experiments.public_windows import HeaderReader
    folder = root/"transfer_ceed"
    pins = json.loads(PINS.read_text())
    rows = []
    for year in YEARS:
        for code in SEED:
            key = code+str(year)
            frame,_,x,_ = inspect(folder,code,year,pins[key])
            ranks = np.unique([0,len(x)//2,len(x)-1,int(np.argmax(frame.source_magnitude))])
            url = source.BASE+f"waveforms{key}.hdf5"
            with h5py.File(HeaderReader(url,block=131072),"r") as h:
                for i in ranks:
                    row = frame.iloc[i]
                    pick = int(round(row.trace_p_arrival_sample))
                    obs = h[row.trace_name][:,pick:pick+500]
                    np.testing.assert_array_equal(obs,x[i])
                    rows.append(dict(region=code,year=year,row=i,pick=pick,checked=obs.size))
            print("Verified",key,len(ranks),flush=True)
            HeaderReader._block.cache_clear()
    pd.DataFrame(rows).to_csv(dest/"transfer_window_checks.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--h5check",action="store_true")
    a = p.parse_args()
    if a.h5check:
        h5check(a.root,a.dest)
    else:
        assemble(a.root,a.dest,a.study)
