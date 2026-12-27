"""Mechanical application of the two registered development screens."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from experiments import wave_design as wd, wave_seal as seal, wave_score as score
from experiments import wave_support as support

TIMES = (1, 3, 5)
SHIFT_KEY = ("thin_method", "thin_reference", "full_method", "full_reference")


def index(records, fields, expected):
    lookup = {tuple(row[k] for k in fields): row for row in records}
    if len(lookup) != len(records) or set(lookup) != set(expected):
        raise ValueError("Incomplete or repeated comparison panel")
    return lookup


def result_rows(public, route, tag, table):
    if table == "scarcity" and route == "B":
        return []
    path = public / f"{route.lower()}_{tag}_{table}.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if any(r["tag"] != tag for r in rows) or {int(r["seconds"]) for r in rows} != set(TIMES):
        raise ValueError("Wrong score identity")
    return rows


def cases(public, route):
    for tag in wd.SPLITS:
        tables = {key: result_rows(public, route, tag, key) for key in
                  ("support", "scores", "pairs", "scarcity", "checks")}
        for sec in TIMES:
            result = {name: [r for r in rows if int(r["seconds"]) == sec] for name, rows in tables.items()}
            yield tag, sec, result


def mixed(tag, stages):
    for stage in stages:
        rows = [r for r in seal.manifest("pairing") if r["tag"] == tag and r["stage"] == stage
                and r["budget"] == "full"]
        total = sum(int(q["pairs"]) for q in rows)
        left = sum(int(q["survived"]) for q in rows)
        if len(rows) != 5 or not total or 5*(total-left) < 4*total:
            return False
    return True


def record_spread(tag):
    selected = {b: {} for b in ("quarter", "records")}
    for r in seal.manifest("splits"):
        if r["tag"] == tag and r["budget"] in selected:
            selected[r["budget"]][int(r["fold"])] = int(r["e_high_seq"])+int(r["p_high_seq"])
    dif = [selected["records"][k]-selected["quarter"][k] for k in range(5)]
    # A repeated sequence can occur in more than one training panel. Require
    # no decreases within any panel and at least one within-panel increase.
    return min(dif) >= 0 and max(dif) > 0


def bit(row, label):
    x = row[label]
    if str(x) not in ("0", "1"):
        raise ValueError("Nonbinary decision")
    return int(x)


def scarcity(comparisons, changes, more):
    trend = True
    low = True
    record = True
    answer = {}
    for control in ("ordinary", "shuffled"):
        keys = {b: score.scarcity_pair(b, control) for b in wd.BUDGETS}
        for b, key in keys.items():
            answer[f"{b}_gain_vs_{control}"] = float(comparisons[key]["gain"])
        a = changes[keys["half"] + keys["full"]]
        b = changes[keys["quarter"] + keys["half"]]
        c = changes[keys["quarter"] + keys["full"]]
        d = changes[keys["quarter"] + keys["records"]]
        trend &= bool(bit(a, "nondecreasing") and bit(b, "nondecreasing")
                      and bit(c, "growth_2pt") and bit(comparisons[keys["quarter"]], "passed"))
        low &= float(c["gain_shift_lo"]) > 0.
        record &= bool(bit(d, "nondecreasing"))
    answer.update(scarcity_trend=int(trend), scarcity_lower=int(trend and low),
                  spread_increased=int(more), scarcity_records=int(trend and more and record))
    return answer


def signals(tag, pairs):
    rows = {}
    for method, (model, ordinary, shuffled) in score.TESTS.items():
        items = (pairs[model, ordinary], pairs[model, shuffled])
        complete = mixed(tag, ("temporal",) if method in ("direct", "probe") else ("center", "distance"))
        both = all(bit(z, "passed") for z in items)
        strong = complete and all(bit(z, "protected_2pct") for z in items)
        robust = strong and all(bit(z, "robust") for z in items)
        rows.update({f"{method}_both": int(both), f"{method}_mixed": int(complete),
                     f"{method}_signal": int(strong), f"{method}_stable": int(robust)})
    return rows


def case(route, tag, sec, result):
    main = score.MAIN[route]
    keys, shifts = score.comparisons(route)
    pair = index(result["pairs"], ("method", "reference"), keys)
    shift = index(result["scarcity"], SHIFT_KEY, shifts)
    scores = {q["method"]: q for q in result["scores"]}
    if len(scores) != len(result["scores"]):
        raise ValueError("Duplicate method")
    proof, = result["checks"]
    counts, = result["support"]
    expected = dict(n=int(counts["n"]), high=int(counts["high"]), folds=5, comparisons=len(keys),
                    methods=len(scores), contrasts=len(shifts), changed_signs=0)
    if (any(int(proof[k]) != val for k, val in expected.items()) or int(counts["draws"]) != 2000
            or int(counts["seed"]) != 28310+list(wd.SPLITS).index(tag)):
        raise ArithmeticError("Missing independent score validation or wrong resampling plan")

    def joint(refs, field="passed"):
        return int(all(bit(pair[main, r], field) for r in refs))

    historical = seal.REFERENCES
    like = score.matched(route)
    rep = score.references(route)
    primary = scores[main]
    other = scores["catExpandedMAE"]
    cost = max(float(pair[main, r]["delta"]) for r in historical)
    gain = min(float(pair[main, r]["gain"]) for r in historical)
    row = dict(tag=tag, seconds=sec, candidate=main, n=expected["n"], high=expected["high"],
               high_sequences=int(counts["high_sequences"]), overall=float(primary["overall"]),
               tail=float(primary["tail"]), misses=int(primary["miss"]),
               false_alarms=int(primary["false_alarm"]), tree_overall=float(other["overall"]),
               tree_tail=float(other["tail"]), tree_misses=int(other["miss"]),
               tree_false_alarms=int(other["false_alarm"]), max_cost=cost, min_gain=gain,
               historical=joint(historical), material=joint(historical, "material"),
               deleted=joint(historical, "robust"), matched=joint(like), representation=joint(rep),
               strict_controls=joint((*historical, "catExpandedRMSE", *like, *rep, "A_X_D")),
               vs_tree=joint(("catExpandedMAE",)), vs_rmse=joint(("catExpandedRMSE",)),
               vs_neural=joint(("mix", "pool")))
    if route == "A":
        row.update(signals(tag, pair))
        row.update(scarcity(pair, shift, record_spread(tag)))
    return row


def screen(rows, route):
    ordered = {(tag, sec) for tag in wd.SPLITS for sec in TIMES}
    if len(rows) != 15 or {(r["tag"], int(r["seconds"])) for r in rows} != ordered:
        raise ValueError("The study requires all fifteen cases")
    if any(row["candidate"] != score.MAIN[route] for row in rows):
        raise ValueError("Wrong primary method")

    def count(field):
        return sum(bit(r, field) for r in rows)

    def coverage(field):
        return len({r["tag"] for r in rows if bit(r, field)})

    basic = ("historical", "material", "deleted", "matched", "representation", "strict_controls",
             "vs_tree", "vs_rmse", "vs_neural")
    table = {k: count(k) for k in basic}
    ready = (table["historical"] == 15 and table["material"] >= 10 and table["matched"] >= 9
             and table["representation"] >= 9 and coverage("representation") >= 4)
    table.update(representation_catalogues=coverage("representation"), strict_screen=int(ready))
    if route == "A":
        for name in score.TESTS:
            field = name+"_signal"
            support_count = coverage(field)
            wins, robust = count(field), count(name+"_stable")
            table.update({name+"_both": count(name+"_both"), field: wins, name+"_stable": robust,
                          name+"_catalogues": support_count,
                          name+"_qualifies": int(wins >= 9 and support_count >= 4 and robust >= 6)})
        table.update({k: count(k) for k in ("scarcity_trend", "scarcity_lower", "scarcity_records")})
        table["scarcity_catalogues"] = coverage("scarcity_trend")
        table["scarcity_qualifies"] = int(table["scarcity_trend"] >= 9 and table["scarcity_catalogues"] >= 4
                                           and table["scarcity_lower"] >= 6 and table["scarcity_records"] >= 6)
        ready = ready and bool(table["D_qualifies"])
    next_step = "replication_only" if ready else ("switch_to_B" if route == "A" else "stop_models")
    return dict(route=route, **table, advance=int(ready), decision=next_step)


def decide(public, route):
    rows = [case(route, tag, sec, panel) for tag, sec, panel in cases(public, route)]
    status = screen(rows, route)
    support.write_table(public, route.lower()+"_cells", rows)
    support.write_table(public, route.lower()+"_decision", [status])
    print(status, flush=True)
    return rows, status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=tuple(score.MAIN))
    parser.add_argument("--public", type=Path, default=support.PUBLIC)
    args = parser.parse_args()
    decide(args.public, args.route)
