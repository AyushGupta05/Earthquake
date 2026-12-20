"""P54. Distinguish station location from source variation in the historical data."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from experiments.overlap import select_frame
from experiments.replay import THRESHOLDS
from experiments.verify_ceed import distance


def lookup(cat,folder,ev,ei,y):
    cols = ["source_latitude_deg","source_longitude_deg","source_magnitude","source_id"]
    if cat=="chile":
        import chile_prep,h5py
        with h5py.File(os.environ["CHILE_H5"],"r") as h:
            table = chile_prep.load_event_meta(h)
        source = table.loc[ev.source_id.astype(str)]
        lat,lon = (source[key].to_numpy()[ei] for key in ("LAT","LON"))
        return lat,lon,ei,ei
    if cat=="geofon":
        from geofon_prep import select
        df = select(pd.read_csv(folder/"metadata.csv",low_memory=False),2000)
    elif cat=="instance":
        from prep_data import CSV
        df = pd.concat([pd.read_csv(CSV[part],usecols=cols,dtype={"source_id":str},keep_default_na=False)
                        for part in ("train","val","test")],ignore_index=True).iloc[np.load(folder/"raw_rows.npy")]
    else:
        df = select_frame(cat,folder)
    np.testing.assert_array_equal((df.mag if cat=="stead" else df.source_magnitude).to_numpy("f4"),y)
    key = (df.source_event_id if cat=="cwa" else df.source_id).to_numpy()
    scoped = df.src_key.to_numpy() if cat=="stead" else key
    return df.source_latitude_deg.to_numpy(float),df.source_longitude_deg.to_numpy(float),key,scoped


def assess(ei,fold,y,t,stlat,stlon,flat,flon,slat,slon,key,scoped):
    tab = pd.DataFrame(dict(event=ei,fold=fold,y=y,lat=slat,lon=slon,source=key,timed=scoped))
    separation = distance(stlat,stlon,slat,slon)
    offset = distance(slat,slon,flat,flon)
    rows = []
    for label,use in [("all",np.ones(len(ei),bool)),("high",y>=t)]:
        a = tab[use]
        events = a.groupby("event")
        items = a.groupby("source",dropna=False)
        original = a.groupby("timed",dropna=False)
        vary = lambda grouper: ((grouper.lat.nunique()>1)|(grouper.lon.nunique()>1)).sum()
        gaps = offset[use]
        sep = separation[use]
        rows.append(dict(subset=label,records=use.sum(),events=events.ngroups,sources=items.ngroups,
            missing=(~np.isfinite(gaps)).sum(),multi_by_event=vary(events),multi_by_source=vary(items),
            multi_by_timed=vary(original),timed_cross_fold=(original.fold.nunique()>1).sum(),
            events_cross_fold=(events.fold.nunique()>1).sum(),sources_cross_fold=(items.fold.nunique()>1).sum(),
            offset_over_1km=(gaps>1.).sum(),offset_over_5km=(gaps>5.).sum(),
            max_offset_km=np.nanmax(gaps),station_match_1m=(sep<.001).sum(),
            median_station_sep_km=np.nanmedian(sep)))
    return rows


def run(root,cat):
    folder = root/cat
    event = pd.read_csv(folder/"events.csv",dtype={"source_id":str},keep_default_na=False,low_memory=False)
    with np.load(folder/"meta.npz") as z:
        ei,fold,y,sta,sto = (z[k] for k in ("event","fold","mag","sta_lat","sta_lon"))
    np.testing.assert_array_equal(fold,event.fold.to_numpy()[ei])
    lat,lon,key,scoped = lookup(cat,folder,event,ei,y)
    if cat=="stead":
        w = pd.DataFrame(dict(fold=fold,event=ei,source=key,timed=scoped,lat=lat,lon=lon))
        wide = w.groupby("event")[["lat","lon"]].transform("nunique").max(axis=1).to_numpy()>1
        repeat = w.groupby("source",dropna=False).fold.transform("nunique").to_numpy()>1
        multi = w.groupby("event").timed.transform("nunique").to_numpy()>1
        np.savez(folder/"location_screen.npz",wide=wide,repeat=repeat,multi=multi,ei=ei)
    return [dict(catalogue=cat,**row) for row in assess(ei,fold,y,THRESHOLDS[cat],sta,sto,
            event.lat.to_numpy(float)[ei],event.lon.to_numpy(float)[ei],lat,lon,key,scoped)]


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--catalogues",nargs="+",choices=tuple(THRESHOLDS),default=list(THRESHOLDS))
    a = p.parse_args()
    sys.path.insert(0,str(a.study.resolve()))
    rows = []
    for cat in a.catalogues:
        result = run(a.root,cat)
        print(result,flush=True)
        rows.extend(result)
    if set(a.catalogues)==set(THRESHOLDS):
        pd.DataFrame(rows).to_csv(a.dest/"location_audit.csv",index=False)
