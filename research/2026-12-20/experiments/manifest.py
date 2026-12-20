"""Pin the exact public-study implementation and three-seed archive weights in use."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import pandas as pd

from experiments.replay import THRESHOLDS
from experiments.screen import HEADS


def fingerprint(path):
    h=sha256()
    with path.open("rb") as file:
        for block in iter(lambda:file.read(1<<20),b""):
            h.update(block)
    return dict(size=path.stat().st_size,sha256=h.hexdigest())


def build(study,weights):
    rows=[]
    for name in ("models","common","prep_data","geofon_prep","stead_prep","chile_prep","cwa_prep"):
        p=study/(name+".py")
        rows.append(dict(kind="implementation",relative_path=p.name,**fingerprint(p)))
    for cat in THRESHOLDS:
        for head in HEADS:
            for suffix in ("","_s2","_s3"):
                d=weights/cat/(head+"_nll"+suffix)
                args=json.loads((d/"record.json").read_text())["args"]
                if args["head"]!=head or args["mode"]!="cv" or int(args["epochs"])!=10:
                    raise ValueError(d.name)
                for name in ["record.json"]+[f"fold{i}_model.pt" for i in range(5)]:
                    p=d/name
                    rows.append(dict(kind="archive",relative_path=str(p.relative_to(weights)),**fingerprint(p)))
    return pd.DataFrame(rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study",type=Path)
    ap.add_argument("weights",type=Path)
    ap.add_argument("--dest",type=Path,default=Path("results"))
    args=ap.parse_args()
    data=build(args.study,args.weights)
    expected=args.dest/"archive_manifest.csv"
    if expected.exists():
        pd.testing.assert_frame_equal(pd.read_csv(expected),data)
    else:
        data.to_csv(expected,index=False)
    info = {k:version(k) for k in ("numpy","torch","pandas","scipy","scikit-learn","h5py","requests")}
    info.update(python=platform.python_version(),os=platform.system(),machine=platform.machine())
    setting=args.dest/"environment.json"
    if not setting.exists():
        setting.write_text(json.dumps(info,indent=2)+"\n")
    print(len(data),"files checked",info)
