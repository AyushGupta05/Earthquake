"""Pin the selected P-wave samples so partial HTTP replays must match the completed data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


PINS = Path(__file__).resolve().parents[1]/"results/window_pins.json"
TARGETS = ("instance","stead",*(f"cwa/{year}" for year in range(2011,2022)),
            *(f"ceed/{year}" for year in range(2019,2024)))


def digest(samples):
    if not samples.flags.c_contiguous or samples.ndim!=3:
        raise ValueError("Expected contiguous three-dimensional waveforms")
    h = sha256()
    view = memoryview(samples).cast("B")
    for j in range(0,len(view),8<<20):
        h.update(view[j:j+(8<<20)])
    return dict(shape=list(samples.shape),dtype=samples.dtype.str,sha256=h.hexdigest())


def expected(sig,path=PINS):
    row = json.loads(path.read_text()).get(sig)
    if row is None:
        raise ValueError("Selection signature not found in the pinned reconstruction")
    return row


def verify(samples,row):
    if digest(samples)!=row["content"]:
        raise ValueError("Downloaded windows differ from the pinned study. Check mirror and selection.")


def run(root,dest,write):
    rows = {}
    if write and dest.exists():
        raise FileExistsError("Choose a new output to record a separate reconstruction")
    for cat in TARGETS:
        folder = root/cat
        checkpoint = json.loads((folder/"raw5.json").read_text())
        raw = np.load(folder/"raw5.npy",mmap_mode="r")
        sig = checkpoint["sig"]
        if len(raw)!=checkpoint["completed"] or sig in rows:
            raise ValueError("Incomplete or repeated selection")
        rows[sig] = dict(source=cat,content=digest(raw))
        print(cat,len(raw),flush=True)
    if write:
        with dest.open("x") as stream:
            stream.write(json.dumps(rows,indent=2)+"\n")
    elif rows!=json.loads(dest.read_text()):
        raise ValueError("Reconstruction differs from the recorded window contents")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default=Path(".cache"),type=Path)
    p.add_argument("--dest",default=PINS,type=Path)
    p.add_argument("--record",action="store_true")
    a = p.parse_args()
    run(a.root,a.dest,a.record)
