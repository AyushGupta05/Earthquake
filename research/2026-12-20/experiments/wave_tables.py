"""Build the fixed public reading tables after scoring, without private files."""
from __future__ import annotations

import argparse
from itertools import product
from math import isfinite
from pathlib import Path

from experiments import wave_public as audit

NAMES = {"chile": "N. Chile", "geofon": "GEOFON", "instance": "INSTANCE",
         "stead": "STEAD", "cwa": "Taiwan"}
CASES = tuple(product(audit.CUT, audit.TIME))
REF = ("catExpandedMAE", "mix", "pool")
STATUS = {"switch_to_B": "Close pairing and run the one registered fallback.",
          "stop_models": "Close the model search.",
          "replication_only": "Eligible for an independent replication only."}


def fmt(x, *, percentage=False, sign=True):
    """Sign-preserving, bounded-precision display. No decisions on rounded values."""
    v = float(x)
    if not isfinite(v):
        return "—"
    n = 2 if percentage else 5
    if percentage:
        v *= 100
    if v == 0:
        return "0"
    return format(v, ("+" if sign else "")+(f".{n}f" if abs(v) >= 10**(-n) else ".2e"))


def pct(x):
    return fmt(x, percentage=True)


def interval(row, key, formatter=fmt):
    a, b = (formatter(row[key+suffix]) for suffix in ("_lo", "_hi"))
    return "—" if "—" in (a, b) else f"[{a}, {b}]"


def flag(x):
    if str(x) not in ("0", "1"):
        raise ValueError("Expected a binary decision")
    return "yes" if int(x) else "no"


def losses(row, prefix=""):
    return " / ".join(fmt(row[prefix+k], sign=False) for k in ("overall", "tail"))


def md(columns, rows):
    def line(r):
        if len(r) != len(columns) or any("|" in str(x) or "\n" in str(x) for x in r):
            raise ValueError("Invalid table cells")
        return "| "+" | ".join(map(str, r))+" |"
    body = [line(columns), line(["---"]+["---:"]*(len(columns)-1))]
    body.extend(line(r) for r in rows)
    if len(body) == 2:
        raise ValueError("Empty section")
    return "\n".join(body)


def inventory(root, route):
    path = root / "wave"
    tables = {tag: dict(audit.load_tag(path, route, tag)) for tag in audit.CUT}
    cells = audit.table(path/(route.lower()+"_cells.csv"), ("tag", "seconds"), audit.CELLS)
    return tables, cells


class Tables:
    def __init__(self, route, summary, tables, cells):
        self.route = route
        self.name = audit.MAIN[route]
        self.summary = summary
        self.data = tables
        self.cells = cells

    def score(self, case, method):
        return self.data[case[0]]["scores"][case+(method,)]

    def compare(self, case, method, reference):
        return self.data[case[0]]["pairs"][case+(method, reference)]

    def grid(self, columns, values):
        return md(["Catalogue", "s", *columns],
                  ([NAMES[c[0]], c[1], *values(c)] for c in CASES))

    def group(self, columns, methods, prefix=""):
        return self.grid(columns, lambda c: [losses(self.score(c, k), prefix) for k in methods])

    def impact(self, c, ref):
        a = self.compare(c, self.name, ref)
        return [fmt(a["delta"]), interval(a, "delta"), fmt(a["delta_tail"]),
                interval(a, "delta_tail"), pct(a["gain"]), flag(a["passed"]),
                flag(a["robust"]), fmt(a["boot_joint"], percentage=True, sign=False)]

    def summary_table(self):
        out = []
        refs = set(k for m, k in audit.panel(self.route)[1] if m == self.name)
        for r in (*REF, audit.RMSE, *sorted(refs-set(REF)-{audit.RMSE})):
            pairs = [self.compare(c, self.name, r) for c in CASES]
            out.append([r, sum(float(p["delta"]) <= 0 for p in pairs),
                        sum(float(p["delta_tail"]) < 0 for p in pairs),
                        *(sum(audit.bit(p, k) for p in pairs)
                          for k in ("passed", "material", "robust"))])
        return md(["Reference", "Overall held", "Tail lower", "Both", "Both at 5%", "Both after deletions"],
                  out)

    def alarms(self, c):
        n = self.data[c[0]]["support"][c]
        a, b = (self.score(c, k) for k in (self.name, audit.TREE))
        h = audit.count(n, "high")
        result = [h, audit.count(n, "n")-h]
        for key in ("miss", "false_alarm"):
            x, y = audit.count(a, key), audit.count(b, key)
            result.extend([y, x, f"{x-y:+d}"])
        return result

    def stability(self, case):
        s = self.data[case[0]]["support"][case]
        r = self.compare(case, self.name, audit.TREE)
        return [s["sequences"], s["high_sequences"], fmt(s["largest_high_share"], percentage=True, sign=False),
                r["empty_draws"], r["deletion_passes"], r["empty_deletions"],
                fmt(r["worst_delta"]), fmt(r["worst_delta_tail"]),
                fmt(r["max_influence"], sign=False), fmt(r["max_influence_tail"], sign=False)]

    def primary(self):
        name, d = self.name, self.summary
        yield f"# {self.route} · {name} on all five historical catalogues"
        yield (f"**{STATUS[d['decision']]}** The primary forecast passes against all three historical "
               f"references in {d['historical']}/15 cases. It reaches a protected 5% gain in "
               f"{d['material']}/15. Both signs survive all single-sequence omissions in {d['deleted']}/15. "
               "The five catalogues were used in development. The Chile entries are historical.")
        yield ("[Protocol](wave-protocol.md) · [Controls](wave-controls.md) · "
               "[Definitions](wave-inference.md) · [Public verification](wave-public.md)")
        yield ("A pass requires strictly lower MAE on true high magnitudes and no greater overall MAE. "
               "The thresholds are 6 in Northern Chile, 7 in GEOFON and 5 elsewhere. "
               "The windows end 1, 3 and 5 seconds after the supplied P pick. "
               "Each case pools the same test recordings across five folds. Decisions precede rounding.")
        rows = [["Historical", d["historical"], "15"], ["At least 5% against all three", d["material"], "10"],
                ["Same inputs, ordinary MAE, RMSE and C", d["matched"], "9"],
                ["Representation controls", d["representation"], "9"],
                ["Catalogues with representation wins", d["representation_catalogues"], "4"]]
        if self.route == "A":
            rows.append(["Additional pairing requirement", flag(d["D_qualifies"]), "yes"])
        yield md(["Development criterion", "Observed", "Required"], rows)
        yield ("D averages ordinary MAE, RMSE and a high-weighted MAE tree. C replaces the last with "
               "another ordinary MAE fit. In the tables, tree denotes the expanded CatBoost MAE reference. "
               "Mixture and pool are the two original neural references. "
               "Paired values give **overall / high MAE** in magnitude units.")
        yield "## Primary and historical references"
        yield self.group(["Tree", "Mixture", "Pool", "Primary"], [*REF, name])
        yield "## Which comparisons pass?"
        yield ("Historical requires both signs against each reference. At 5% adds the required "
               "relative high reduction. Stable retains both signs against all three after each "
               "single-sequence omission. The last two columns test the matched heads and representations.")
        yield self.grid(["Historical", "At 5%", "Stable", "Heads", "Representations"],
                        lambda c: [flag(self.cells[c][k])
                                   for k in ("historical", "material", "deleted", "matched", "representation")])
        yield "## Matched heads on exactly the same representation"
        stem = name[:-1]
        yield self.group(["MAE", "RMSE", "C", "D"], [stem+x for x in ("mae", "rmse", "C", "D")])
        yield "## All references compared directly with the primary forecast"
        yield ("Each row counts cases out of 15. A win in one column and a win in another can occur "
               "on different cases. Both at 5% and Both after deletions each also require the original "
               "joint pass. Deletion stability checks signs without reimposing the 5% margin. "
               "Historical implementations and internal candidates are described in the "
               "[historical audit](wave-history.md).")
        yield self.summary_table()

    def uncertainty(self):
        yield "## Paired changes versus the tree"
        yield ("Changes subtract the reference from the primary MAE. Negative favors the primary. "
               "Gain is the percentage by which high MAE fell, so positive favors the primary. "
               "Intervals are 2.5th and 97.5th percentiles over 2,000 resamples of whole sequences "
               "within folds. Stable checks both signs after every single-sequence omission. "
               "Joint % is the share of nonempty draws passing both signs. The forecasts stay fixed. "
               "In INSTANCE two folds each contain one sequence. They keep [44.27% of records and "
               "47.64% of high records fixed](wave-exposure.md) in every draw. These summaries do "
               "not measure variation across training draws or guarantee a future result.")
        yield self.grid(["Overall Δ", "Interval", "High Δ", "Interval", "Gain %", "Pass", "Stable", "Joint %"],
                        lambda c: self.impact(c, audit.TREE))
        yield "## Influence of individual sequences versus the tree"
        yield ("Largest % gives the largest share of high recordings from one sequence. Empty draws "
               "and empty omissions have no high recordings. Successful omissions must pass both "
               "signs. Worst is the largest primary-minus-tree difference after an omission. "
               "Influence is the largest absolute change to that difference from omitting one sequence. "
               "The four extrema can occur on different omissions.")
        yield self.grid(["Sequences", "High sequences", "Largest %", "Empty draws",
                         "Successful omissions", "Empty omissions", "Worst overall Δ", "Worst high Δ",
                         "Overall influence", "High influence"],
                        self.stability)
        yield "## Event weighting and the quality screen"
        yield ("Event columns average within each eligible event first. Clean columns restrict the "
               "record-level calculation to the P67 quality screen. Each entry is overall / high MAE. "
               "The main decision uses all retained records.")
        yield self.grid(["Tree event", "Primary event", "Tree clean", "Primary clean"],
                        lambda c: [losses(self.score(c, k), p)
                                   for p in ("event_", "clean_") for k in (audit.TREE, self.name)])
        yield "## Misses and false positives at the magnitude threshold"
        yield ("High and lower are the denominators for misses and false positives respectively. "
               "Changes subtract the tree count from the primary count. Positive means more mistakes. "
               "All observations here are already detected earthquake records. No live alert rate follows.")
        yield self.grid(["High", "Lower", "Tree misses", "Primary misses", "Δ",
                         "Tree false", "Primary false", "Δ"], self.alarms)

    def track(self, c, track):
        spec = audit.TRACK[track]
        paired = spec.format("pair")
        ys = []
        for k in audit.CONTROL:
            edge = self.compare(c, paired, spec.format(k))
            ys.extend((fmt(edge["delta"]), pct(edge["gain"]), interval(edge, "gain", pct)))
        return ys+[flag(self.cells[c][track+"_"+field]) for field in ("signal", "stable")]

    def pairing(self):
        yield "## Paired training with matched inputs and readouts"
        yield ("X uses the original features, F adds fixed waveform summaries. Center learns the "
               "within-event amplitude correction. Pair adds two predicted distances to peer residuals. "
               "Ordinary and Shuffled use the same budget with independent-record responses and "
               "reassigned peer groups respectively. The representation requirement compares D on Pair "
               "against D on F, Ordinary and Shuffled.")
        yield self.group(["X", "F", "Center", "Ordinary", "Shuffled", "Pair"],
                         ["A_"+v+"_D" for v in ("X", "F", "center", "ordinary", "shuffled", "pair")])
        yield ("The paired signal requires at least 2% lower high MAE and no larger overall MAE "
               "against **both** matched controls, with effective shuffling. Stable also retains "
               "the signs against both after every single-sequence omission. Qualification requires "
               "nine signals across four catalogues, with six stable. Only D decides advancement. "
               "Effective shuffling counts all eligible links. "
               "[Many high links can survive](wave-overlap.md), and [auxiliary weights can change](wave-exposure.md).")
        labels = {"D": "Tree ensemble D", "mae": "Ordinary MAE tree",
                  "direct": "Direct neural median", "probe": "MAE tree on frozen neural features"}
        d = self.summary
        yield md(["Readout", "Both signs", "Signal", "Catalogues", "Stable", "Qualifies"],
                 [[labels[name], *(d[name+"_"+suffix] for suffix in ("both", "signal", "catalogues", "stable")),
                   flag(d[name+"_qualifies"])] for name in labels])
        yield ("The following tables align controls within each readout. Overall changes are Pair "
               "minus the indicated control. Positive high gains favor Pair, in percent. "
               "Intervals give the paired sequence bootstrap range for the relative gain. "
               "The direct network is fitted on E. Its separate tree probe is fitted on P.")
        for name, label in labels.items():
            yield "### "+label
            if name != "D":
                yield self.group(["Ordinary", "Shuffled", "Pair"],
                                 [audit.TRACK[name].format(a) for a in (*audit.CONTROL, "pair")])
            yield self.grid(["Δ vs ordinary", "Gain %", "Interval", "Δ vs shuffled", "Gain %",
                             "Interval", "Signal", "Stable"], lambda c: self.track(c, name))

    def thin(self, c, control):
        edges = {b: (audit.pilot(b, "pair"), audit.pilot(b, control)) for b in audit.SIZES}
        data = self.data[c[0]]["scarcity"]
        sub = data[c+edges["quarter"]+edges["full"]]
        spread = data[c+edges["quarter"]+edges["records"]]
        qp = self.compare(c, *edges["quarter"])
        return [*(pct(self.compare(c, *edges[b])["gain"]) for b in audit.SIZES),
                fmt(qp["delta"]), pct(sub["gain_shift"]), interval(sub, "gain_shift", pct),
                pct(spread["gain_shift"]), interval(spread, "gain_shift", pct)]

    def scarcity(self):
        d = self.summary
        yield "## Scarcity of independent high sequences"
        yield (f"**Trend in {d['scarcity_trend']}/15 across {d['scarcity_catalogues']}/5 catalogues.** "
               f"Trend with positive lower endpoints in {d['scarcity_lower']}/15, matched-record condition in "
               f"{d['scarcity_records']}/15. The scarcity criterion {'passes' if d['scarcity_qualifies'] else 'fails'}. "
               "Thresholds are nine trends across four catalogues, at least six with positive lower "
               "endpoints against both controls and at least six meeting the record condition. "
               "The last two sets can differ.")
        yield ("All four budgets and all three encoders use the same smaller MAE tree. "
               "Only training changes. Full, Half and Quarter retain nested sets of rare sequences. "
               "Records matches Quarter's high and lower recording counts per role while spreading "
               "high recordings over more sequences when possible. Positive gains mean lower "
               "paired high MAE. Quarter overall Δ is paired minus control. Q−F and Q−R subtract "
               "Full and Records from Quarter in percentage points. Each interval uses within-draw "
               "differences. One nested training draw leaves training variability unmeasured.")
        for k in audit.CONTROL:
            yield "### Paired versus "+k
            yield self.grid(["Full %", "Half %", "Quarter %", "Records %", "Quarter overall Δ",
                             "Q−F", "Interval", "Q−R", "Interval"], lambda c: self.thin(c, k))
        yield ("Trend requires gains against both controls to rise or stay level at each step, with "
               "at least two points of growth from Full to Quarter and both error signs at Quarter. "
               "Lower also needs positive Q−F lower endpoints. More sequences checks the training "
               "counts. Record check requires Trend, More sequences and nonnegative Q−R against both.")
        yield self.grid(["Trend", "Lower", "More sequences", "Record check"],
                        lambda c: [flag(self.cells[c][k]) for k in ("scarcity_trend", "scarcity_lower",
                                                                    "spread_increased", "scarcity_records")])

    def fallback(self):
        yield "## The single fallback"
        yield ("Positive restricts the amplitude slope in the direct quantile model. Signed allows "
               "either sign, with matched training resources. The downstream tree has no monotonicity "
               "constraint. Representation compares Positive D jointly with Signed D and the fixed "
               "features F under D. A is the earlier paired primary. Direct refers to the network median.")
        yield self.group(["A", "F", "Signed D", "Positive D", "Signed direct", "Positive direct"],
                         ["A_pair_D", "A_F_D", "B_signed_D", "B_positive_D",
                          "B_signed_direct", "B_positive_direct"])
        yield "### Positive D versus Signed D"
        yield self.grid(["Overall Δ", "Interval", "High Δ", "Interval", "Gain %", "Pass", "Stable", "Joint %"],
                        lambda c: self.impact(c, "B_signed_D"))

    def sources(self):
        yield "## Underlying tables"
        prefix = self.route.lower()
        d = self.summary
        yield (f"[Decision](../results/wave/{prefix}_decision.csv) · "
               f"[Cases](../results/wave/{prefix}_cells.csv) · "
               f"[Forecast seal](../results/wave/seal_{prefix}.csv) · "
               "[Training roles](../results/wave/splits.csv) · [Training links](../results/wave/pairing.csv)")
        files = ["scores", "pairs", "support", "checks"]
        if self.route == "A":
            files.append("scarcity")
        yield md(["Catalogue", *[x.capitalize() for x in files]],
                 [[NAMES[tag], *(f"[CSV](../results/wave/{prefix}_{tag}_{k}.csv)" for k in files)]
                  for tag in audit.CUT])
        yield (f"These tables were generated after checking {d['score_rows']:,} scores, "
               f"{d['pair_rows']:,} paired comparisons and {d['contrast_rows']:,} scarcity contrasts. "
               f"The verification used {d['exact_flags_needed']} exact flags to resolve rounding "
               "boundaries. An em dash denotes an undefined numeric quantity. "
               f"The aggregate SHA-256 is {d['aggregate_sha256']}.")
        yield ("[Generator](../experiments/wave_tables.py) · "
               "[Checker](../experiments/wave_public.py) · [Reproduction](wave-reproduce.md)")

    def render(self):
        sections = [self.primary(), self.uncertainty()]
        sections.extend([self.pairing(), self.scarcity()] if self.route == "A" else [self.fallback()])
        sections.append(self.sources())
        return "\n\n".join(x for section in sections for x in section)+"\n"


def build(route, root=Path("results"), **pins):
    root = Path(root)
    summary = audit.verify(route, root, **pins)[route]
    tables, cells = inventory(root, route)
    text = Tables(route, summary, tables, cells).render()
    if audit.fingerprint(audit.output_files(route), root/"wave") != summary["aggregate_sha256"]:
        raise ValueError("Aggregate changed during rendering")
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("route", choices=["A", "B"])
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--check", type=Path, help="Compare with a Markdown document instead of printing")
    for category in ("seal", "aggregate"):
        for route in ("a", "b"):
            p.add_argument(f"--{category}-{route}")
    args = vars(p.parse_args())
    path = args.pop("check")
    report = build(**args)
    if path is None:
        print(report, end="")
    elif path.read_bytes() != report.encode("utf8"):
        raise ValueError("Published tables differ from verified aggregates")
    else:
        print(f"Verified {path}")


if __name__ == "__main__":
    main()
