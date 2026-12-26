"""P67 input inventory. Check the small, private cache subset needed for independent retraining."""
import argparse
import io
import json
from pathlib import Path

import numpy as np

from experiments.manifest import fingerprint
from experiments.replay import THRESHOLDS


STATS = {"train_std_full.npy":(121699.73931147323,121054.76767741227,101352.32305181556),
         "train_mean_full.npy":(-47.33670478526004,-88.3753111067324,-28.06743893487101)}


def constants(study,source):
    """Reproduce only six published normalization values. Never overwrite a file."""
    import hashlib
    if not (study/"common.py").is_file() or not (study/"models.py").is_file():
        raise FileNotFoundError("Expected the original tailrisk directory")
    out = {}
    for name,values in STATS.items():
        raw = io.BytesIO()
        np.save(raw,np.array(values,dtype="<f8"),allow_pickle=False)
        b = raw.getvalue()
        if {"size":len(b),"sha256":hashlib.sha256(b).hexdigest()}!=source[name]:
            raise ValueError("Unexpected normalized constant or NumPy file format")
        path = study.parent/name
        if path.exists() and path.read_bytes()!=b:
            raise FileExistsError(f"Refusing to replace different {name}")
        out[path] = b
    for path,b in out.items():
        if not path.exists():
            with path.open("xb") as f:
                f.write(b)


def names(tag):
    fields = ["meta.npz","motion.npz","spectra.json","spectra.npy","overlap.npz","shared_origins.npz"]
    if tag not in THRESHOLDS:
        raise ValueError("Unknown dataset")
    raw = {"geofon":["native.npy"],"chile":["raw_pick.npy"]}
    return [tag+"/"+name for name in fields+raw.get(tag,["raw5.npy","raw_rows.npy"])]


def inventory(root,tags,expected=None):
    items = {}
    for tag in tags:
        for f in names(tag):
            value = fingerprint(root/f)
            if expected is not None and value!=expected[f]:
                raise ValueError("Changed prepared file "+f)
            items[f] = value
        print(tag,len(names(tag)),"input files",flush=True)
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("constants","paths","record","check"))
    p.add_argument("--study",type=Path,default=Path("../../tailrisk"))
    p.add_argument("--source",type=Path,default=Path("results/source_hashes.json"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--manifest",type=Path,default=Path("results/fresh/inputs.json"))
    p.add_argument("--tags",nargs="+",choices=tuple(THRESHOLDS),default=list(THRESHOLDS))
    a = p.parse_args()
    if len(a.tags)!=len(set(a.tags)):
        p.error("Do not repeat a dataset")
    if a.action=="constants":
        constants(a.study,json.loads(a.source.read_text()))
        print("Verified three scale and three mean constants")
    elif a.action=="paths":
        for tag in a.tags:
            for f in names(tag):
                print(f)
    else:
        record = a.action=="record"
        if record and (a.manifest.exists() or set(a.tags)!=set(THRESHOLDS)):
            p.error("Use a new manifest and all five datasets for a new collection")
        data = inventory(a.root,a.tags,None if record else json.loads(a.manifest.read_text()))
        if record:
            a.manifest.parent.mkdir(exist_ok=True,parents=True)
            with a.manifest.open("x") as stream:
                stream.write(json.dumps(data,sort_keys=True,indent=2)+"\n")
        print("Files",len(data),"bytes",sum(v["size"] for v in data.values()))


if __name__=="__main__":
    main()
