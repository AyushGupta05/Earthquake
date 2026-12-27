"""Build and verify a compact reading copy of the public study. Python 3.10+."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from experiments import wave_public as audit
from experiments import wave_tables as tables
from experiments import wave_reference as reference


def overview(root, summaries):
    """One row per task, time and route. Use the recorded signs, never rounded MAEs."""
    rows = []
    for route in summaries:
        data, cells = tables.inventory(root, route)
        for tag, sec in tables.CASES:
            c, d = cells[tag, sec], data[tag]
            primary = audit.MAIN[route]
            q = d["pairs"][tag, sec, primary, audit.TREE]
            row = dict(route=route, catalogue=tag, seconds=sec, threshold=audit.CUT[tag],
                       n=c["n"], high=c["high"], high_sequences=c["high_sequences"])
            for label, name in (("primary", primary), ("tree", audit.TREE), ("mix", "mix"), ("pool", "pool")):
                score = d["scores"][tag, sec, name]
                for k in ("overall", "tail"):
                    row[label+"_"+k] = score[k]
            for k in ("delta", "delta_tail", "gain", "delta_lo", "delta_hi", "delta_tail_lo",
                      "delta_tail_hi", "boot_joint", "robust"):
                row["vs_tree_"+k] = q[k]
            for k in ("vs_tree", "vs_neural", "historical", "material", "deleted", "matched", "representation",
                      "misses", "tree_misses", "false_alarms", "tree_false_alarms", "D_signal", "scarcity_trend"):
                row[k] = c.get(k, "")
            rows.append(row)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("ascii")


def inventory(routes):
    """No directory scans. Individual inputs, predictions and fitted states stay private."""
    names = {"experiments/wave_"+name+".py" for name in ("public", "tables", "reference", "bundle")}
    names.update("artifacts/"+k+".pdf" for k in ("wave-study", "hidden-links", "correspondence"))
    names.update("results/"+k for k in audit.frozen_files())
    names.update(f"results/wave/reference_{r.lower()}.csv" for r in routes)
    if "B" in routes:
        names.add("results/wave/slopes.csv")
    for r in routes:
        names.update("results/wave/"+k for k in audit.output_files(r))
        names.update(f"results/wave/{k}_{r.lower()}.csv" for k in ("replay", "resample", "stress"))
    names.update("results/wave/"+k+".csv" for k in
                 ("auxiliary", "favorable", "phase", "composition", "fixed", "label_links", "overlap", "permutation_weights",
                  "reuse", "stations", "blocks", "gaussian", "cycle", "boundary", "mean_check", "centering",
                  "theory_information"))
    return names


def stress_table(path, refs):
    """Only the two odds floors can be blank, precisely for a failed high sign."""
    rows = {}
    with path.open(encoding="utf8", newline="") as stream:
        data = csv.DictReader(stream, strict=True)
        cols = data.fieldnames
        need = {"tag", "seconds", "reference", "stress_odds_floor", "original_odds_floor"}
        audit.need(cols and all(cols) and len(cols) == len(set(cols)) and need.issubset(cols),
                   "Missing or duplicate stress columns")
        for rec in data:
            empty = {name+"_odds_floor" for name in ("original", "stress")
                     if not audit.bit(rec, name+"_high_ok")}
            audit.need(None not in rec and None not in rec.values() and
                       {k for k, v in rec.items() if not v} == empty, "Incorrect missing entries")
            key = rec["tag"], audit.count(rec, "seconds"), rec["reference"]
            audit.need(key not in rows, "Repeated stress comparison")
            previous = 0.
            for name in ("original", "stress"):
                field = name+"_odds_floor"
                floor = float("inf") if field in empty else audit.number(rec, field)
                audit.need(previous <= floor, "Inconsistent odds floors")
                # The exact cutoff can round to one from either side.
                if floor != 1.:
                    audit.need(int(floor < 1.) == audit.bit(rec, name+"_both"), "Invalid floor decision")
                previous = floor
            rows[key] = rec
    audit.need(set(rows) == {(k, t, v) for k, t in audit.CELLS for v in refs}, "Stress coverage differs")
    return rows


def favorable(path, data):
    """Aggregate consistency. Optimizing weights requires private sequence sums."""
    keys = {(k, t, m) for k, t in audit.CELLS for m in audit.TRACK}
    rows = audit.table(path, ("tag", "seconds", "readout"), keys)
    for (k, t, m), rec in rows.items():
        base = data[k]["support"][k, t]
        audit.same(rec, {key: audit.count(base, key) for key in ("high_sequences", "sequences")})
        previous, flag = 1., 1
        for label in ("high", "both"):
            field = label+"_minimum"
            ratio = float("inf") if rec[field] == "inf" else audit.number(rec, field)
            feasible = audit.bit(rec, label+"_possible_125")
            audit.need(previous <= ratio and feasible <= flag, "Inconsistent favorable ratios")
            if ratio != 1.25:
                audit.need(feasible == int(ratio < 1.25), "Invalid favorable flag")
            previous, flag = ratio, feasible
        name = audit.TRACK[m].format
        counts = []
        for control in audit.CONTROL:
            pair = data[k]["pairs"][k, t, name("pair"), name(control)]
            n = audit.count(base, "draws")-audit.count(pair, "empty_draws")
            rate = audit.number(pair, "boot_protected_2pct")
            win = audit.count(rec, control+"_count")
            audit.need(0 < n == audit.count(rec, "nonempty") and 0 <= win <= n and win/n == rate,
                       "Inconsistent resample bound")
            counts.append(win)
        audit.same(rec, {"intersection_upper": min(counts)})


def phase(path, data):
    """Verify the observed coverage and arithmetic, without access to archived picks."""
    heads = {"D": ("A_F_D", "A_X_D"), "mae": ("A_F_mae", audit.TREE)}
    panels = ("all", "later5", "inside")
    keys = {(k, t, a, m) for k, t in audit.CELLS for a in panels for m in heads}
    rows = audit.table(path, ("tag", "seconds", "subset", "head"), keys)
    stats = ("n", "high", "high_events", "high_sequences")
    coverage = tuple(s+"_"+v for s in ("inside", "later", "unknown") for v in stats[:2])
    losses = ("x_overall", "x_tail", "f_overall", "f_tail")
    changes = ("delta", "delta_tail", "gain", "best_delta", "best_delta_tail", "worst_delta", "worst_delta_tail")
    flags = ("passed", "material", "robust")
    for (k, t, panel, m), row in rows.items():
        source = data[k]["support"][k, t]
        base = rows[k, t, "all", "D"]
        match = rows[k, 5 if panel == "later5" else t, panel, "D"]
        audit.same(row, {key: base[key] for key in coverage})
        audit.same(row, {key: match[key] for key in stats})
        n, h, ev, seq = (audit.count(row, key) for key in stats)
        audit.need(0 <= seq <= ev <= h <= n, "Invalid phase subgroup")
        for name in stats[:2]:
            audit.need(sum(audit.count(row, s+"_"+name) for s in ("inside", "later", "unknown"))
                       == audit.count(source, name), "Phase totals differ")
            expected = (source[name] if panel == "all" else row["inside_"+name] if panel == "inside" else
                        rows[k, 5, "all", "D"]["later_"+name])
            audit.same(row, {name: expected})
        if panel == "all":
            audit.same(row, {key: source[key] for key in stats})
        if h < 10 or seq < 3:
            audit.need(row["status"] == "insufficient" and all(row[key] == "na" for key in losses+changes+flags),
                       "Reporting an unsupported timing subset")
            continue
        audit.need(row["status"] == "scored", "Missing timing comparisons")
        a, b, c, d = (audit.number(row, key) for key in losses)
        audit.need(min(a, b, c, d) >= 0 and b > 0, "Impossible phase losses")
        for field, value in (("delta", c-a), ("delta_tail", d-b), ("gain", 1-d/b)):
            audit.close(audit.number(row, field), value, field)
        z = {key: audit.number(row, key) for key in changes}
        for field in ("delta", "delta_tail"):
            audit.need(z["best_"+field] <= z[field] <= z["worst_"+field], "Invalid phase extrema")
        win = z["delta"] <= 0 and z["delta_tail"] < 0
        robust = win and z["worst_delta"] <= 0 and z["worst_delta_tail"] < 0
        audit.same(row, dict(passed=int(win), robust=int(robust)))
        if z["gain"] != .05:
            audit.same(row, dict(material=int(win and z["gain"] > .05)))
        if panel == "all":
            f, x = heads[m]
            p = data[k]["pairs"][k, t, f, x]
            for field in changes:
                audit.close(z[field], audit.number(p, field), field)
            for code, method in (("x", x), ("f", f)):
                for field in ("overall", "tail"):
                    audit.close(audit.number(row, code+"_"+field),
                                audit.number(data[k]["scores"][k, t, method], field), field)
            audit.same(row, {key: audit.bit(p, key) for key in flags})


def supplement(root, route):
    """Check replay coverage and sizes of the independently verified comparisons."""
    base, r = root/"wave", route.lower()
    signed = audit.table(base/f"seal_{r}.csv", ("tag", "fold", "seconds"), audit.ALL)
    replay = audit.table(base/f"replay_{r}.csv", ("tag", "fold", "seconds"), audit.ALL)
    design = audit.table(base/"splits.csv", ("tag", "fold", "budget"),
                         {(tag, f, b) for tag in audit.CUT for f in audit.FOLD for b in audit.SIZES})
    totals = {"states": 0, "forecasts": 0, "reused": 0, "features": 0}
    for key, rec in replay.items():
        tag, fold, sec = key
        seal = signed[key]
        n = audit.count(seal, "n")
        reused = 2*n if route == "A" and (fold or sec != 1) else 0
        sizes = {b: tuple(audit.count(design[tag, fold, b], k) for k in ("e_rows", "p_rows"))
                 for b in audit.SIZES}
        e, p = sizes["full"]
        width = (105*(p+n) + 12*sum(i+j+n for i, j in sizes.values()) if route == "A" else 8*(e+p+n))
        audit.same(rec, dict(features=width, route=route, signed=seal["signed"], states=audit.count(seal, "states"),
                             reused=reused, n=n, forecasts=(41 if route == "A" else 10)*n-reused))
        for name in totals:
            totals[name] += audit.count(rec, name)
    recheck = audit.table(base/f"resample_{r}.csv", ("tag", "seconds"), audit.CELLS)
    data, cells = tables.inventory(root, route)
    if route == "A":
        favorable(base/"favorable.csv", data)
        phase(base/"phase.csv", data)
    _, pairs, shifts = audit.panel(route)
    for tag in audit.CUT:
        support = data[tag]["support"]
        for sec in audit.TIME:
            row = recheck[tag, sec]
            counts = support[tag, sec]
            nseq = audit.count(counts, "sequences")
            empty = audit.count(data[tag]["pairs"][tag, sec, audit.MAIN[route], audit.TREE], "empty_draws")
            audit.same(row, dict(empty_draws=empty, interval_checks=4*(len(pairs)+len(shifts)),
                                 exact_checks=10+12*len(pairs)+6*len(shifts),
                                 route=route, pairs=len(pairs), shifts=len(shifts), omissions=nseq*len(pairs),
                                 draws=2000, sequences=nseq, rate_checks=3*len(pairs),
                                 **{k: audit.count(counts, k) for k in ("n", "high", "high_sequences")}))
            for name in ("point", "interval", "omission"):
                audit.need(audit.number(row, "max_"+name+"_error") >= 0, "Negative deviation")
    refs = (audit.HIST | audit.matched(route) | audit.representations(route)
            | {audit.RMSE, "A_X_D", "A_center_D" if route == "A" else "A_pair_D"})
    stress = stress_table(base/f"stress_{r}.csv", refs)
    for k, t in audit.CELLS:
        for ref in refs:
            x = stress[k, t, ref]
            audit.same(x, dict(route=route, method=audit.MAIN[route],
                               **{v: audit.count(cells[k, t], v) for v in ("n", "high", "high_sequences")}))
            p = data[k]["pairs"][k, t, audit.MAIN[route], ref]
            audit.same(x, {"original_both": audit.bit(p, "passed"),
                           "original_overall_ok": int(audit.number(p, "delta") <= 0),
                           "original_high_ok": int(audit.number(p, "delta_tail") < 0)})
            for field in ("delta", "delta_tail"):
                audit.close(audit.number(x, field), audit.number(p, field), field)
            for kind, field in (("misses", "miss"), ("false", "false_alarm")):
                left, right = (data[k]["scores"][k, t, v] for v in (audit.MAIN[route], ref))
                u, v = audit.count(left, field), audit.count(right, field)
                new, repaired = (audit.count(x, c+"_"+kind) for c in ("new", "repaired"))
                denom = audit.count(x, "high") if kind == "misses" else audit.count(x, "n")-audit.count(x, "high")
                audit.need(new-repaired == u-v and new <= u and repaired <= v and v+new <= denom,
                           "Different threshold errors")
            audit.need(sum(audit.count(x, "seq_"+v) for v in ("improved", "tied", "worse"))
                       == audit.count(x, "high_sequences"), "Incomplete high sequence counts")
            for z in ("original", "stress"):
                audit.need(audit.bit(x, z+"_both") == audit.bit(x, z+"_overall_ok")*audit.bit(x, z+"_high_ok"),
                           "Invalid joint comparison")
            audit.need(audit.bit(x, "stress_both") <= audit.bit(x, "original_both"), "Stress reversed a failure")
        wins = all(audit.bit(stress[k, t, ref], "original_both") for ref in audit.HIST)
        audit.need(int(wins) == audit.bit(cells[k, t], "historical"), "Different historical result")
    return totals


def instructions(revision, summaries):
    url = f"https://github.com/AyushGupta05/Earthquake/tree/{revision}/research/2026-12-20"
    blob = url.replace('/tree/', '/blob/')
    lines = []
    for route, s in summaries.items():
        lines.append(f"| {route} | {s['historical']}/15 | {s['material']}/15 | {s['matched']}/15 | "
                     f"{s['representation']}/15 | {s['decision']} |")
    controls = " and ".join(f"[{r} comparisons](results/wave/reference_{r.lower()}.csv)" for r in summaries)
    return f"""# Learning from earthquake recordings

Open [the research decision](artifacts/wave-study.pdf) or [the compact table](overview.csv).
For the mathematical arguments see [the decision problem](artifacts/correspondence.pdf)
and [hidden links](artifacts/hidden-links.pdf). All earthquake comparisons are retrospective.
No independent or operational validation is claimed.

| Route | Historical | At least 5% | Matched heads | Representation | Action |
|---|---:|---:|---:|---:|---|
{chr(10).join(lines)}

## Reading overview.csv

Each row is a complete catalogue and prefix. A uses physical peers in training.
B, if present, is the one prespecified fallback. No forecast uses a second station.
The tree is expanded CatBoost MAE. Mix and pool are the original neural references.
Tail means the true high-label subset, including misses. MAEs are in magnitude units.

* Delta is candidate minus tree. Gain is one minus the tail MAE ratio, as a fraction.
* Interval endpoints summarize 2,000 stratified sequence resamples with forecasts fixed.
  The joint proportion uses draws with high records. Robust means every one-sequence
  omission retained both signs against the tree. These are descriptive checks.
* For binary flags, one means the condition holds, zero means it fails and blank means inapplicable.
  Historical uses all three references. Material also requires 5% lower high MAE.
  Deleted requires both signs after every single-sequence omission against all three.
  D_signal is the pairing check for the primary tree ensemble. Scarcity_trend is only
  one part of the scarcity rule. Counts of errors are for already detected earthquakes.

## Comparing the controls

Use {controls} to see every method with recorded pairwise comparisons against all
three historical references. This is a post-score display of precomputed results.
Only rows marked primary determine the research decision. The columns overall_held,
tail_lower, historical, material and deleted use all three references. The
vs_tree columns and threshold count changes use expanded CatBoost MAE alone.
Positive miss_change and false_alarm_change mean more mistakes.

X uses the old inputs. F adds fixed waveform features. Ordinary learns residuals
without a peer target. Pair uses peer responses. Center learns only the first
stage of Pair. Shuffled reassigns groups. D averages the MAE, RMSE and high-weighted
MAE trees. C replaces the last with a second ordinary MAE tree. N denotes neural
readouts. If B is present, Positive and Signed use different slope constraints.
A control with more wins cannot replace the designated forecast after scoring.

When B is present, slopes.csv counts signs across training, readout and evaluation
roles. Records recur across folds and times. These entries include repeated
events. B was completed after the original time limit. See the
[completion note]({blob}/docs/wave-completion.md) and [control audit]({blob}/docs/wave-b-review.md).

The [favorable mix analysis](results/wave/favorable.csv) asks how far the weights of
observed sequences would have to move to make both pairing comparisons pass.
An inf entry means no strictly positive weights work. Intersection_upper is an
upper bound on joint successes in the original resamples. The [explanation]({blob}/docs/wave-favorable.md)
distinguishes this post-score check from the registered decision.

The [timing check](results/wave/phase.csv) compares F with X on all recordings,
on a fixed subset where the archived S pick falls outside five seconds and on
the subset with an S pick inside each window. Entries marked na are intentionally
withheld for low support. Timing is used only to interpret the fixed forecasts.
See [the support and limits]({blob}/docs/wave-phase.md).

## Offline verification

From this extracted directory run the following with Python 3.10 or newer.
No external packages or private records are required.

~~~sh
python3 -B -S -m experiments.wave_bundle
~~~

The command checks the listed files, reconstructs decisions and overview from public
tables, and cross-checks selected coverage and threshold counts. A bundle can be
replaced together with its own checksums. Compare the ZIP hash or the independent
release digests in the [source study]({url}). Verification cannot establish source
authenticity by itself. Reproducing the actual forecasts needs the private archives.

The [protocol]({blob}/docs/wave-protocol.md), [controls]({blob}/docs/wave-controls.md)
and [replay guide]({blob}/docs/wave-reproduce.md) explain the full calculation.
""".encode()


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def make(root, route, revision, pins):
    audit.need(bool(re.fullmatch("[0-9a-f]{40}", revision)), "Use a full public revision")
    for label in (["a", "b"] if route == "B" else ["a"]):
        for kind in ("seal", "aggregate"):
            pin = pins.get(kind+"_"+label)
            audit.need(bool(pin), "An independently recorded digest is required")
            audit.digest(pin)
    results = root/"results"
    summaries = audit.verify(route, results, **pins)
    totals = {r: supplement(results, r) for r in summaries}
    for r in summaries:
        path = results/"wave"/f"reference_{r.lower()}.csv"
        audit.need(path.read_bytes() == reference.encode(list(reference.rows(r, results))),
                   "Different control table for "+r)
    files = {name: (root/name).read_bytes() for name in sorted(inventory(summaries))}
    for name, body in files.items():
        if (not body or re.search(rb"/(?:Users|home)/[^/]+/|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
                                  rb"(?:ghp|ghs)_[A-Za-z0-9]{34,}", body)):
            raise ValueError("Unexpected content in "+name)
    files["overview.csv"] = overview(results, summaries)
    files["README.md"] = instructions(revision, summaries)
    hashes = {name: sha256(data).hexdigest() for name, data in files.items()}
    files["evidence.json"] = encode(dict(route=route, revision=revision, digests=pins,
                                         decisions=summaries, replay=totals, sha256=hashes))
    return files


def pack(files, output):
    """Create a new archive only. Keep timestamps and member order fixed."""
    with ZipFile(output, "x") as z:
        for name, body in sorted(files.items()):
            item = ZipInfo("earthquake-study/"+name, date_time=(2026, 12, 26, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, body, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(output) as z:
        audit.need(z.testzip() is None and len(z.namelist()) == len(files), "Corrupt archive")
        for name, body in files.items():
            audit.need(z.read("earthquake-study/"+name) == body, "Changed bytes for "+name)
    return sha256(output.read_bytes()).hexdigest()


def check(root):
    d = json.loads((root/"evidence.json").read_bytes())
    audit.need(d["route"] in audit.MAIN, "Unknown release")
    files = make(root, d["route"], d["revision"], d["digests"])
    for name, body in files.items():
        audit.need((root/name).read_bytes() == body, "File differs from the recorded release: "+name)
    return len(files), d["decisions"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, help="New destination ZIP. Without this, verify an extracted bundle.")
    p.add_argument("--revision")
    p.add_argument("--route", choices=("A", "B"))
    for kind in ("seal", "aggregate"):
        for label in ("a", "b"):
            p.add_argument(f"--{kind}-{label}")
    opts = vars(p.parse_args())
    output = opts.pop("pack")
    if not output:
        if any(opts.values()):
            p.error("Only a new bundle needs build options")
        count, decisions = check(Path("."))
        print("Checked", count, "listed files and reconstructed the public comparisons.")
        for route, item in decisions.items():
            print(route, item["decision"], item["aggregate_sha256"])
        return
    route, revision = opts.pop("route"), opts.pop("revision")
    if not route or not revision:
        p.error("Supply a route and source revision")
    files = make(Path("."), route, revision, opts)
    print(pack(files, output), output)


if __name__ == "__main__":
    main()
