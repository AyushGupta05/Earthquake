"""Rebuild the historical Northern Chile cache from a local archive, with its recorded settings."""
import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Path to the original tailrisk/ at fa20323")
    parser.add_argument("source", type=Path, help="chile_train_dev_full3000.hdf5")
    parser.add_argument("output", type=Path, help="New directory for generated data")
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"Missing {args.source}")
    sys.path.insert(0, str(args.study.resolve()))
    import chile_prep

    ref = json.loads((args.study / "results/chile_folds.json").read_text())
    args.output.mkdir(exist_ok=False, parents=True)
    chile_prep.SRC = args.source
    chile_prep.OUT = args.output
    # Preserve the exact historical pick channel, regardless of the physical interpretation.
    sys.argv = ["chile_prep.py", "--order", ref["component_order_in_source"],
                "--trigger", str(ref["trigger"]), "--snr", str(ref["snr"])]
    chile_prep.main()
    cur = json.loads((args.output / "folds.json").read_text())
    for key in ("records", "traces_seen", "events", "clusters", "folds"):
        if cur[key] != ref[key]:
            raise ValueError(f"Fold replication failed for {key}: {cur[key]} vs {ref[key]}")
    print("Historical Chile counts and fold summaries match.")


if __name__ == "__main__":
    main()
