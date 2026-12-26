"""Index public INSTANCE and STEAD files for small, P-aligned range reads."""
import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.public_windows import MIRROR, scan


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    for cat in ["instance", "stead"]:
        root = args.root / cat
        idx = root / "index.json"
        if idx.exists():
            continue
        csv_root = root if cat == "instance" else root / "raw"
        m = pd.read_csv(csv_root / "metadata.csv", usecols=["trace_name"])
        buckets = sorted(set(m.trace_name.str.split("$", n=1, regex=False).str[0]), key=lambda x: int(x[6:]))
        print(cat, len(m), len(buckets), flush=True)
        d = scan(MIRROR + ("instancecounts" if cat == "instance" else cat) + "/waveforms.hdf5", buckets)
        idx.write_text(json.dumps(d))


if __name__ == "__main__":
    main()
