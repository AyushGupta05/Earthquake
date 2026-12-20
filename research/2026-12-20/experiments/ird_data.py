"""Fetch the pinned Zenodo version of the Imbalanced Regression Dataset Repository."""
import argparse
from hashlib import md5, sha256
import json
from pathlib import Path
import re
import subprocess
import time

import pandas as pd

HOST="https://zenodo.org/api/records/17429036"


def fetch(url, path):
    tmp=path.with_suffix(path.suffix+".tmp")
    subprocess.run(["curl","-fsSL","--max-time","120","--retry","3",
                    "--proto","=https",url,"-o",str(tmp)],check=True)
    tmp.replace(path)
    time.sleep(1.5)


def download(directory, names=None, retrieve=False):
    directory.mkdir(exist_ok=True,parents=True)
    catalogue=directory/"catalogue.json"
    if not catalogue.is_file() and retrieve:
        fetch(HOST,catalogue)
    metadata=json.loads(catalogue.read_text())
    if int(metadata["id"])!=17429036:
        raise ValueError("Dataset version changed")
    rows=[]
    for f in sorted(metadata["files"],key=lambda f:f["key"]):
        name=f["key"]
        if names and name not in names:
            continue
        if not re.fullmatch(r"[a-zA-Z0-9_-]+\.csv",name):
            raise ValueError("Unexpected filename")
        path=directory/name
        if not path.is_file() and retrieve:
            print("Retrieving",name,flush=True)
            fetch(HOST+"/files/"+name+"/content",path)
        raw=path.read_bytes()
        if len(raw)!=int(f["size"]) or "md5:"+md5(raw).hexdigest()!=f["checksum"]:
            raise ValueError("Check original Zenodo file "+name)
        rows.append(dict(file=name,bytes=len(raw),sha256=sha256(raw).hexdigest()))
    if names and set(names)!={r["file"] for r in rows}:
        raise ValueError("File absent from Zenodo catalogue")
    return pd.DataFrame(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(".cache/ird"))
    parser.add_argument("--download",action="store_true")
    parser.add_argument("names",nargs="*")
    a=parser.parse_args()
    frame=download(a.root,a.names,a.download)
    print("Verified",len(frame),"public source files")
    if not a.names:
        frame.to_csv("results/ird_manifest.csv",index=False)
