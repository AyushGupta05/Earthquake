"""Reader's table of all precomputed comparisons with the three historical references.

This is post-score presentation only. It neither fits a model nor chooses a candidate.
"""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
import sys

from experiments import wave_public as audit
from experiments import wave_tables as tables


def methods(route):
    names, comparisons, _ = audit.panel(route)
    return sorted(k for k in names if all((k, ref) in comparisons for ref in audit.HIST))


def rows(route, root):
    data, cells = tables.inventory(root, route)
    for tag, sec in tables.CASES:
        case = tag, sec
        d = data[tag]
        coverage = d["support"][case]
        scores = d["scores"]
        for method in methods(route):
            s = scores[case+(method,)]
            edges = {key: d["pairs"][case+(method, key)] for key in audit.HIST}
            e = edges[audit.TREE]
            tree = scores[case+(audit.TREE,)]
            row = dict(route=route, catalogue=tag, seconds=sec, method=method,
                       primary=int(method == audit.MAIN[route]), threshold=audit.CUT[tag])
            row.update({k: coverage[k] for k in ("n", "high", "high_events", "high_sequences")})
            row.update({k: s[k] for k in ("overall", "tail", "below", "event_overall", "event_tail",
                                           "clean_overall", "clean_tail", "miss", "false_alarm")})
            for ref, label in zip(tables.REF, ("tree", "mix", "pool"), strict=True):
                for k in ("overall", "tail"):
                    row[label+"_"+k] = scores[case+(ref,)][k]
                row["pass_"+label] = edges[ref]["passed"]
            for field in ("miss", "false_alarm"):
                row["tree_"+field] = tree[field]
                row[field+"_change"] = audit.count(s, field)-audit.count(tree, field)
            row.update({"vs_tree_"+k: e[k] for k in
                        ("delta", "delta_lo", "delta_hi", "delta_tail", "delta_tail_lo", "delta_tail_hi",
                         "gain", "gain_lo", "gain_hi", "material", "robust", "boot_joint", "empty_draws",
                         "worst_delta", "worst_delta_tail")})
            row["overall_held"] = int(all(audit.number(r, "delta") <= 0 for r in edges.values()))
            row["tail_lower"] = int(all(audit.number(r, "delta_tail") < 0 for r in edges.values()))
            for label, key in (("historical", "passed"), ("material", "material"), ("deleted", "robust")):
                row[label] = int(all(audit.bit(r, key) for r in edges.values()))
            audit.need(row["historical"] == row["overall_held"]*row["tail_lower"],
                       "Inconsistent three-reference pass")
            if row["primary"]:
                audit.same(cells[case], {k: row[k] for k in ("historical", "material", "deleted")})
            yield row


def encode(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode("ascii")


def build(route, root=Path("results"), **pins):
    summary = audit.verify(route, root, **pins)[route]
    result = list(rows(route, root))
    audit.need(len(result) == len(methods(route))*len(audit.CELLS), "Lost comparisons")
    audit.need(sum(r["primary"] for r in result) == len(audit.CELLS), "Primary row count")
    for key in ("historical", "material", "deleted"):
        audit.need(sum(r[key] for r in result if r["primary"]) == summary[key], "Decision changed")
    audit.need(audit.fingerprint(audit.output_files(route), root/"wave") == summary["aggregate_sha256"],
               "Release changed while reading")
    return encode(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=tuple(audit.MAIN))
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--check", type=Path)
    for kind in ("seal", "aggregate"):
        for label in ("a", "b"):
            p.add_argument(f"--{kind}-{label}")
    args = vars(p.parse_args())
    check = args.pop("check")
    output = build(**args)
    if check is None:
        sys.stdout.buffer.write(output)
    elif check.read_bytes() != output:
        raise ValueError("The reading table and published comparisons differ")
    else:
        print(f"Verified {check} with {len(output.splitlines())-1} rows")


if __name__ == "__main__":
    main()
