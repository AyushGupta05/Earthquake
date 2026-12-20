"""Check study metadata hashes. Fetch a missing public CSV only when explicitly requested."""
import argparse
import json
from pathlib import Path

import requests

from experiments.manifest import fingerprint
from experiments.public_windows import MIRROR


def csv_sources():
    urls = {
        "geofon/metadata.csv": "geofon/metadata.csv",
        "instance/metadata.csv":"instancecounts/metadata.csv",
        "stead/raw/metadata.csv":"stead/metadata.csv",
    }
    for y in range(2011,2022):
        urls[f"cwa/metadata_{y}.csv"] = f"cwa/metadata_{y}.csv"
    for y in range(2019,2024):
        urls[f"ceed/metadatanc{y}.csv"] = f"ceed/metadatanc{y}.csv"
    return {key:MIRROR+url for key,url in urls.items()}


def obtain(path,url,target):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(".partial.csv")
    with requests.get(url,stream=True,timeout=(20,180)) as response:
        response.raise_for_status()
        with tmp.open("wb") as out:
            for block in response.iter_content(1<<20):
                out.write(block)
                if out.tell()>target["size"]:
                    raise ValueError(f"Unexpected length of {url}")
    if fingerprint(tmp)!=target:
        raise ValueError(f"Public metadata have changed at {url}")
    tmp.replace(path)


def run(a):
    targets = json.loads(a.manifest.read_text()) if a.manifest.exists() else {}
    if not targets and (not a.record or a.download or a.only):
        raise ValueError("Expected a complete metadata manifest")
    current = {}
    for name,url in csv_sources().items():
        if a.only and name.split("/")[0] not in a.only:
            continue
        path = a.root/name
        if not path.exists() and a.download:
            obtain(path,url,targets[name])
        current[name] = fingerprint(path)
    if not a.only:
        for name,path in {
            "chile_archive":a.chile_source, "instance_responses":a.responses,
            "instrument_inventory":a.study.parent/"research/2026-10-09/phase2/instrument_inventory.py",
            **{name:a.study.parent/name for name in ("train_mean_full.npy","train_std_full.npy",
                 "train_full_metadata.csv","val_metadata.csv","test_metadata.csv")}}.items():
            if path is None:
                raise ValueError("Specify --chile-source and --responses for the complete check")
            current[name] = fingerprint(path)
    if targets:
        changed = [k for k,v in current.items() if targets.get(k)!=v]
        if changed:
            raise ValueError(f"Input files changed {changed}")
    else:
        with a.manifest.open("x") as out:
            json.dump(current,out,indent=2)
            out.write("\n")
    print("Verified",len(current),"source files",sum(d["size"] for d in current.values()),"bytes")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study",type=Path)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--manifest",type=Path,default=Path("results/source_hashes.json"))
    ap.add_argument("--chile-source",type=Path)
    ap.add_argument("--responses",type=Path)
    ap.add_argument("--only",choices=("geofon","instance","stead","cwa","ceed"),nargs="+")
    ap.add_argument("--record",action="store_true",help="Create the initial manifest of existing files")
    ap.add_argument("--download",action="store_true",help="Download missing CSV inputs and verify bytes")
    run(ap.parse_args())
