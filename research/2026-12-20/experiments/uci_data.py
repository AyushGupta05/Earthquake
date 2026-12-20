"""Small nonseismic checks using public UCI regression tasks (see docs/transfer.md)."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json

import numpy as np
import pandas as pd
import requests

FILES = {
    "dc": ("275/bike+sharing+dataset.zip", "hour.csv"),
    "seoul": ("560/seoul+bike+sharing+demand.zip", "SeoulBikeData.csv"),
    "appliances": ("374/appliances+energy+prediction.zip", "energydata_complete.csv"),
    "abalone": ("1/abalone.zip", "abalone.data")
}


def load(folder, key):
    with ZipFile(folder/f"{key}.zip") as z:
        name = next(x for x in z.namelist() if x.split("/")[-1]==FILES[key][1])
        raw = BytesIO(z.read(name))
    if key=="abalone":
        df = pd.read_csv(raw,header=None)
        x = pd.get_dummies(df.iloc[:,:-1],columns=[0])
        y = df.iloc[:,-1]
        group = np.arange(len(y))
    else:
        df = pd.read_csv(raw,encoding="latin1")
        if key=="dc":
            ts = pd.to_datetime(df.dteday)
            x = df.drop(columns=["dteday","instant","registered","casual","cnt"]).copy()
            y = df.cnt
            hour = df.hr
        if key=="seoul":
            ts = pd.to_datetime(df.iloc[:,0],format="%d/%m/%Y")
            y = df.iloc[:,1]
            x = pd.get_dummies(df.iloc[:,2:])
            hour = df.iloc[:,2]
        if key=="appliances":
            ts = pd.to_datetime(df.date,format="%Y-%m-%d %H:%M:%S")
            y = df.Appliances
            x = df.drop(columns=["date","lights","Appliances","rv1","rv2"]).copy()
            hour = ts.dt.hour+ts.dt.minute/60
        if not ts.is_monotonic_increasing:
            raise ValueError("Check time order")
        x["dayofweek"] = ts.dt.dayofweek
        x["monthofyear"] = ts.dt.month
        x["sin_time"] = np.sin(2*np.pi*hour/24)
        x["cos_time"] = np.cos(2*np.pi*hour/24)
        group = (ts.dt.normalize()-ts.dt.normalize().min()).dt.days.to_numpy()
    x,y = np.asarray(x,float),np.asarray(y,float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Unexpected missing values")
    return x,y,group


def download(folder, results):
    folder.mkdir(exist_ok=True,parents=True)
    info = {}
    for name,(ident,member) in FILES.items():
        path = folder/f"{name}.zip"
        url = "https://archive.ics.uci.edu/static/public/"+ident
        if not path.is_file():
            resp = requests.get(url, timeout=90)
            resp.raise_for_status()
            with ZipFile(BytesIO(resp.content)) as z:
                if z.testzip() is not None or member not in [x.split("/")[-1] for x in z.namelist()]:
                    raise ValueError("Invalid archive")
            path.write_bytes(resp.content)
        x,_,group = load(folder,name)
        info[name] = dict(url=url, sha256=sha256(path.read_bytes()).hexdigest(),
                          n=len(group), units=len(np.unique(group)), columns=x.shape[1])
        print(name, info[name], flush=True)
    dest = results/"uci_sources.json"
    if dest.exists() and json.loads(dest.read_text())!=info:
        raise ValueError("Dataset or schema version changed")
    dest.write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/uci"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args=p.parse_args()
    download(args.root,args.dest)
