"""Read-only replay of public waveform aggregates using the Python standard library."""
from __future__ import annotations

import argparse
import ast
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import inf, isclose, isfinite, isnan, log, log1p, nextafter, ulp
from pathlib import Path
import re


CUT = dict(chile=6, geofon=7, instance=5, stead=5, cwa=5)
TIME = (1, 3, 5)
FOLD = range(5)
CELLS = set(product(CUT, TIME))
ALL = set(product(CUT, FOLD, TIME))
SIZES = ("full", "half", "quarter", "records")
SHIFTS = (("half", "full"), ("quarter", "half"), ("quarter", "full"),
          ("records", "full"), ("quarter", "records"))
CONTROL = ("ordinary", "shuffled")
ARMS = ("pair", *CONTROL)
HEADS = ("mae", "rmse", "repeat", "tilt", "C", "D")
TRACK = {"D": "A_{}_D", "mae": "A_{}_mae", "direct": "N_{}_direct", "probe": "N_{}_probe"}
MAIN = {"A": "A_pair_D", "B": "B_positive_D"}
TREE = "catExpandedMAE"
RMSE = "catExpandedRMSE"
HIST = {TREE, "mix", "pool"}
OLD = HIST | {RMSE, "P248", "P274", "ordinary", "plain", "LDS", "DenseWeight",
              "empirical", "bonferroni", "pareto", "MagNet", "AMAG", "CREIME"} | {
                  "raw_"+k for k in ("mae", "mse", "lds", "fds", "both", "bmc")}
PRIOR = {"A_pair_D", "A_F_D", "A_F_mae", "A_F_rmse", "A_X_D"}
PRIMARY = ("historical", "material", "deleted", "matched", "representation", "strict_controls",
           "vs_tree", "vs_rmse", "vs_neural")
SHIFT_KEYS = ("thin_method", "thin_reference", "full_method", "full_reference")


def fingerprint(names, root):
    """Bind the explicit file list and bytes independently of CSV parsing order."""
    items = {name: sha256((root / name).read_bytes()).hexdigest() for name in names}
    return sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def frozen_files():
    yield "fresh/inputs.json"
    yield "decision/diagnostics/earthquake_folds.csv"
    yield from ("wave/inputs.csv", "wave/splits.csv", "wave/pairing.csv", "wave/launchers.json")
    for tag in CUT:
        yield f"fresh/{tag}_pilot_splits.csv"
        for source in ("support", "scores"):
            yield f"decision/earthquake/{tag}_{source}.csv"
        for k, t in product(FOLD, TIME):
            yield f"decision/earthquake/{tag}_f{k}_s{t}.json"


FROZEN = "745d1f3bae1c52dd93523b67ecd7055a02dd1dfb57c12d26fd9b0dfc14e9645c"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def number(row, name, missing=False):
    raw = row[name]
    if missing and str(raw) == "nan":
        return float("nan")
    v = float(raw)
    need(isfinite(v), f"Nonfinite {name}")
    if not v:
        need(not re.search("[1-9]", re.split("[eE]", str(raw))[0]), f"Underflow in {name}")
    return v


def count(row, name):
    s = str(row[name])
    need(s.isascii() and s.isdecimal() and str(int(s)) == s, f"Invalid count in {name}")
    return int(s)


def bit(row, name):
    n = count(row, name)
    need(n <= 1, f"Nonbinary {name}")
    return n


def same(row, expected, complete=False):
    """Copies between public tables should round trip with no numerical drift."""
    if complete:
        need(set(row) == set(expected), f"Wrong fields {set(row) ^ set(expected)}")
    for k, x in expected.items():
        if isinstance(x, float):
            actual = number(row, k, isnan(x))
            ok = x == actual or (isnan(x) and isnan(actual))
        elif isinstance(x, str):
            ok = x == row[k]
        else:
            ok = int(x) == count(row, k)
        need(ok, f"{k} expected {x}, found {row[k]}")


def close(x, y, name):
    need(isclose(x, y, rel_tol=2.e-11, abs_tol=2.e-11), f"Inconsistent {name}")


def digest(x):
    need(re.fullmatch(r"[a-f0-9]{64}", x) and x != "0"*64, "Invalid digest")
    return x


def table(path, keys, expected=None):
    """Reject duplicate keys and malformed CSV rows before making an index."""
    result = {}
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        cols = reader.fieldnames
        need(cols and all(cols) and len(set(cols)) == len(cols) and set(keys) <= set(cols),
             f"Invalid header in {path}")
        for r in reader:
            need(None not in r and all(r.values()), f"Incomplete row in {path}")
            key = tuple(count(r, k) if k in ("fold", "testfold", "seconds") else r[k] for k in keys)
            need(key not in result, f"Repeated {key} in {path}")
            result[key] = r
    if expected is not None:
        need(set(result) == set(expected), f"Missing or unexpected keys in {path}")
    return result


def pilot(budget, arm):
    return f"pilot_{budget}_{arm}"


def matched(route):
    return {MAIN[route][:-1]+suffix for suffix in ("mae", "rmse", "C")}


def representations(route):
    return {"A_F_D", "A_ordinary_D", "A_shuffled_D"} if route == "A" else {"A_F_D", "B_signed_D"}


def panel(route):
    """Enumerate registered heads and comparison edges without importing the scorer."""
    need(route in MAIN, "Unknown route")
    principal = OLD | matched(route) | representations(route) | {"A_X_D", "A_F_mae", "A_F_rmse"}
    pairs = set(product([MAIN[route]], principal))
    changes = set()
    if route == "A":
        methods = OLD | {f"A_{arm}_{head}" for arm, head in product((*ARMS, "X", "F"), HEADS)}
        methods |= {"A_center_"+h for h in ("mae", "rmse", "tilt", "D")}
        methods |= {pilot(b, k) for b, k in product(SIZES, ARMS)}
        methods |= {f"N_{k}_{h}" for k, h in product(ARMS, ("direct", "probe"))}
        pairs |= set(product([MAIN["A"]], ("A_center_D", "A_ordinary_mae", "A_shuffled_mae",
                                            "N_ordinary_probe")))
        for template in TRACK.values():
            pairs |= set(product([template.format("pair")], HIST | {template.format(k) for k in CONTROL}))
        for h in ("C", "rmse", "tilt"):
            pairs |= set(product(["A_pair_"+h], {TREE} | {f"A_{k}_{h}" for k in CONTROL}))
        pairs |= set(product(("A_F_D", "A_F_mae", "A_X_D", "A_center_D", "A_ordinary_D",
                              "A_shuffled_D"), HIST))
        pairs.add(("A_F_D", "A_X_D"))
        for k in CONTROL:
            edges = {b: (pilot(b, "pair"), pilot(b, k)) for b in SIZES}
            pairs.update(edges.values())
            changes.update(edges[a]+edges[b] for a, b in SHIFTS)
    else:
        methods = OLD | PRIOR | {f"B_{arm}_{h}" for arm, h in product(("positive", "signed"),
                                                                      (*HEADS, "direct"))}
        pairs |= set(product([MAIN["B"]], ("A_pair_D", "B_positive_direct", "B_signed_mae", "B_signed_C")))
        for h in ("D", "C", "mae", "rmse", "tilt", "direct"):
            pairs |= set(product(["B_positive_"+h], HIST | {"B_signed_"+h}))
        pairs |= set(product(["B_signed_D"], HIST))
    return methods, pairs, changes


def manifests(root):
    """Read only the public frozen design, old aggregate scores and archive identities."""
    need(fingerprint(frozen_files(), root) == FROZEN, "Historical evidence or frozen design changed")
    public, prior = root / "wave", root / "decision" / "earthquake"
    splits = table(public/"splits.csv", ("tag", "fold", "budget"), product(CUT, FOLD, SIZES))
    groups = table(public/"pairing.csv", ("tag", "fold", "budget", "stage"),
                   {(t, k, b, s) for t, k, b, s in product(CUT, FOLD, SIZES, ("center", "distance"))}
                   | {(t, k, "full", "temporal") for t, k in product(CUT, FOLD)})
    inputs = table(public/"inputs.csv", ("tag", "seconds"), CELLS)
    design, archive, old, support = {}, {}, {}, {}
    for tag in CUT:
        mixing = {}
        for stage in ("center", "distance", "temporal"):
            sample = [groups[tag, f, "full", stage] for f in FOLD]
            total = sum(count(r, "pairs") for r in sample)
            mixing[stage] = total > 0 and 5*sum(count(r, "survived") for r in sample) <= total
        spread = []
        split_file = root / "fresh" / f"{tag}_pilot_splits.csv"
        outer = table(split_file, ("testfold",), ((k,) for k in FOLD))
        for f in FOLD:
            budget = {b: splits[tag, f, b] for b in SIZES}
            growth = 0
            for part in ("e_", "p_"):
                n = count(budget["full"], part+"high_seq")
                q = budget["quarter"]
                same(budget["half"], {part+"high_seq": (n+1)//2})
                same(q, {part+"high_seq": (n+3)//4})
                expanded = min(n, count(q, part+"high"))
                same(budget["records"], {part+"high_seq": expanded, part+"high": count(q, part+"high"),
                                         part+"rows": count(q, part+"rows")})
                growth += expanded - count(q, part+"high_seq")
            spread.append(growth)
        design[tag] = (mixing["center"] and mixing["distance"], mixing["temporal"],
                       min(spread) >= 0 and max(spread) > 0)
        past = table(prior/f"{tag}_scores.csv", ("seconds", "method"))
        original = table(prior/f"{tag}_support.csv", ("seconds",), ((t,) for t in TIME))
        for t in TIME:
            src, row = inputs[tag, t], original[t,]
            same(src, {"roles": sha256(split_file.read_bytes()).hexdigest(), "n": count(row, "n"),
                       "high": count(row, "high"), "check_rows": 257})
            support[tag, t] = dict(n=count(row, "n"), high=count(row, "high"), threshold=float(CUT[tag]),
                                   events=count(row, "events"), high_events=count(row, "high_events"),
                                   sequences=count(row, "blocks"), high_sequences=count(row, "high_blocks"),
                                   largest_high_share=number(row, "largest_high_share"), folds=5, draws=2000,
                                   seed=28310+list(CUT).index(tag),
                                   clean_n=sum(count(x, "test_clean") for x in outer.values()))
            old[tag, t] = {k: past[t, k] for k in OLD}
            hashes = []
            for f in FOLD:
                ident = f"{tag}_f{f}_s{t}"
                meta = json.loads((prior/(ident+".json")).read_text())
                part = outer[f,]
                n = count(part, "test")
                ids = ast.literal_eval(part["digest"])
                role = dict(zip(("fit", "cal", "weights", "test"), ids, strict=True))
                same(meta["identity"], dict(task=tag, stage="earthquake", seconds=t, fold=f,
                                            threshold=float(CUT[tag]), **role))
                same(meta, dict(key=ident, stage="earthquake", count=n, rows=ids[-1], features=src["legacy"]))
                need(OLD <= meta["forecast_id"].keys(), "Missing historical competitor")
                hashes.append(digest(meta["sha256"]))
                archive[tag, f, t] = n, hashes[-1]
            same(src, {"historic": sha256(json.dumps(hashes, separators=(",", ":")).encode()).hexdigest()})
    with (prior.parent/"diagnostics"/"earthquake_folds.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["role"] == "unflagged" and row["reference"] in HIST:
                key = row["task"], count(row, "seconds")
                same(row, {"n": support[key]["clean_n"]})
                support[key]["clean_high"] = count(row, "n_high")
                for name, field in (("method", "mae"), ("reference", "base")):
                    saved = old[key][row[name]]
                    saved["clean_overall"] = number(row, field)
                    saved["clean_tail"] = number(row, field+"_high")
    for k in ("P248", "P274"):
        for refs, expected in (({TREE}, 4), ({"mix", "pool"}, 15), (HIST, 4)):
            wins = sum(all(number(x[k], "mae") <= number(x[r], "mae")
                           and number(x[k], "mae_high") < number(x[r], "mae_high")
                           for r in refs) for x in old.values())
            need(wins == expected, f"Earlier {k} comparison changed")
    return design, archive, old, support


def seal(public, route, archive, expected=None):
    path = public / f"seal_{route.lower()}.csv"
    identity = sha256(path.read_bytes()).hexdigest()
    if expected is not None:
        need(identity == expected, f"Wrong {route} forecast seal")
    rows = table(path, ("tag", "fold", "seconds"), ALL)
    targets, signed = {}, set()
    for (tag, fold, t), r in rows.items():
        n, original = archive[tag, fold, t]
        # A has 12 embeddings, 12 pilot readouts, six full-budget views and
        # three probes. Only the first deadline stores shared neural fits.
        if route == "A":
            runs, states = 33+3*(t == 1), 108+3*(t == 1)+2*(t == 1 and fold == 0)
        else:
            runs, states = 2+2*(t == 1), 8+6*(t == 1)
        same(r, dict(route=route, n=n, archive=original, runs=runs, states=states))
        target = digest(r["targets"])
        need(targets.setdefault(tag, target) == target, "Outcome identity varies within catalogue")
        signed.add(digest(r["signed"]))
    need(len(signed) == len(ALL) and len(set(targets.values())) == len(CUT), "Repeated signature")
    return identity, targets, signed


METRICS = dict(overall="mae", tail="mae_high", below="mae_below", event_overall="event_mae",
               event_tail="high_event_mae", tail_bias="high_bias")
LOSSES = ("overall", "tail", "below", "event_overall", "event_tail", "clean_overall", "clean_tail")
ALARMS = ("hit", "miss", "false_alarm")


def check_support(row, expected):
    same(row, expected)
    clean, high = count(row, "clean_n"), count(row, "high")
    clean_high = count(row, "clean_high")
    need(max(0, high+clean-count(row, "n")) <= clean_high <= min(clean, high), "Wrong clean support")
    mixed = count(row, "mixed_events")
    low_events = count(row, "events")-count(row, "high_events")+mixed
    need(mixed <= count(row, "high_events") and 1 <= low_events <= count(row, "n")-high,
         "Impossible mixed event count")
    size, peak = count(row, "high_sequences"), number(row, "largest_high_share")
    eff = number(row, "effective_high_sequences")
    need(0. < peak <= 1. and 1 <= size <= min(high, count(row, "high_events"))
         and 1./peak-1.e-10 <= eff <= min(size, 1./peak**2)+1.e-10,
         "Invalid effective support")
    largest = round(high*peak)
    need(largest/high == peak and size-1 <= high-largest <= (size-1)*largest,
         "Impossible largest sequence")
    # Sum of squared sequence counts has the same parity as the total.
    squares = round(high*high/eff)
    need(squares > 0 and (squares-high) % 2 == 0 and high**2/float(squares) == eff,
         "Effective support inconsistent with integer sequence sizes")
    # Keep one largest group and spread the remainder as evenly as possible.
    q, r = divmod(high-largest, max(1, size-1))
    minimum = largest**2+(size-1-r)*q**2+r*(q+1)**2
    # At the other extreme, fill groups up to the peak starting with ones.
    q, r = divmod(high-size, max(1, largest-1))
    maximum = q*largest**2+(size-q)+r*(r+2)
    need(minimum <= squares <= maximum, "Impossible sequence sum of squares")


def check_scores(scores, support, old):
    n, h = count(support, "n"), count(support, "high")
    c, ch = count(support, "clean_n"), count(support, "clean_high")
    for name, row in scores.items():
        loss = {k: number(row, k) for k in LOSSES}
        need(min(loss.values()) >= 0. and abs(number(row, "tail_bias")) <= loss["tail"]*(1.+2.e-11),
             f"Impossible error in {name}")
        need(bool(loss["overall"]) == bool(loss["tail"] or loss["below"]),
             f"Inconsistent zero total error in {name}")
        close(loss["overall"], (loss["tail"]*h + loss["below"]*(n-h))/n, name)
        # Clean and flagged errors partition each side of the threshold.
        all_clean, high_clean = c*loss["clean_overall"], ch*loss["clean_tail"]
        for key, size, used, mass in (("tail", h, ch, high_clean),
                                      ("below", n-h, c-ch, all_clean-high_clean)):
            total = size*loss[key]
            cancellation = 2.e-11*all_clean if key == "below" else 0.
            tol = cancellation+2.e-11*total
            need(-cancellation <= mass <= total+tol and (used or mass <= cancellation)
                 and (used < size or total-mass <= tol),
                 f"Inconsistent clean {key} error in {name}")
        for key, size, field in (("overall", n, "events"), ("tail", h, "high_events")):
            events = count(support, field)
            # The recording total weights each event's MAE by a count
            # between 1 and size - events + 1.
            means, total = events*loss["event_"+key], size*loss[key]
            tol = 2.e-11*total
            need(means-tol <= total <= means*(size-events+1)+tol,
                 f"Inconsistent event {key} error in {name}")
        if not count(support, "mixed_events"):
            # With homogeneous events the difference between the two sums
            # of event means is entirely due to below-threshold events.
            groups, high = count(support, "events"), count(support, "high_events")
            all_means = groups*loss["event_overall"]
            high_means = high*loss["event_tail"]
            below = (n-h)*loss["below"]
            residual = all_means-high_means
            tol = 2.e-11*max(all_means, high_means)
            need(below/(n-h-(groups-high)+1)-tol <= residual <= below+tol,
                 f"Inconsistent below-threshold event error in {name}")
        need(count(row, "hit")+count(row, "miss") == h and count(row, "false_alarm") <= n-h,
             f"Alarm denominator in {name}")
        if not loss["tail"]:
            same(row, dict(miss=0))
        if not loss["below"]:
            same(row, dict(false_alarm=0))
        if not count(row, "hit"):
            close(number(row, "tail_bias"), -loss["tail"], f"all high alarms missed for {name}")
        if name in old:
            for new, prior in METRICS.items():
                close(number(row, new), number(old[name], prior), f"archived {name} {new}")
            same(row, {k: count(old[name], k) for k in ALARMS})
            if name in HIST | {"P248", "P274"}:
                for k in ("clean_overall", "clean_tail"):
                    close(loss[k], number(old[name], k), f"archived {name} {k}")
    for suffix, archive in (("mae", TREE), ("rmse", RMSE)):
        if "A_X_"+suffix in scores:
            same(scores["A_X_"+suffix], {k: scores[archive][k] for k in (*LOSSES, "tail_bias", *ALARMS)})
    # For each three-way mean the triangle inequality bounds every reported
    # MAE from above and below. Bias is linear, including on the high subset.
    for name, row in scores.items():
        if not name.endswith(("_C", "_D")):
            continue
        pieces = [name[:-1]+k for k in ("mae", "rmse", "repeat" if name.endswith("_C") else "tilt")]
        if not set(pieces) <= scores.keys():
            continue
        for k in (*LOSSES, "tail_bias"):
            vals = [number(scores[p], k) for p in pieces]
            total = 3*number(row, k)
            if k == "tail_bias":
                close(total, sum(vals), f"ensemble bias for {name}")
            else:
                need(2*max(vals)-sum(vals)-2.e-10 <= total <= sum(vals)+2.e-10, f"Bad ensemble {name}")


def span(x, *, exact_zero=True):
    """Rounding interval. The raw verifier also certifies zeros of point changes."""
    if exact_zero and x == 0.:
        return Fraction(), Fraction()
    value = Fraction(x)
    return ((Fraction(nextafter(x, -inf))+value)/2, (value+Fraction(nextafter(x, inf)))/2)


def intersect(*spans):
    lo = max(a for a, _ in spans)
    hi = min(b for _, b in spans)
    need(lo <= hi, "Reported numbers have incompatible rounding intervals")
    return lo, hi


def difference(a, b):
    return a[0]-b[1], a[1]-b[0]


def sign(x):
    return (x > 0)-(x < 0)


def cutoff(bounds, divisor, reported, unresolved):
    """A printed tie may require the archived exact flag. Count every such use."""
    threshold = Fraction(1, divisor)
    if bounds[0] >= threshold:
        return 1
    if bounds[1] < threshold:
        return 0
    unresolved.append(divisor)
    return reported


def check_gain(row, loss, ref):
    """The printed paired difference survives when two printed MAEs tie."""
    delta = number(row, "delta_tail")
    d = intersect(span(delta), difference(span(loss), span(ref)))
    gain = number(row, "gain", True)
    log_gain = number(row, "log_gain", True)
    need(isnan(gain) == (ref == 0.) and isnan(log_gain) == (loss == 0. or ref == 0.),
         "Incorrect undefined effect")
    if not ref:
        return None
    need(sign(gain) == -sign(delta), "Inconsistent tail-gain sign")
    if loss:
        need(sign(log_gain) == -sign(delta), "Inconsistent log-gain sign")
        close(log_gain, log(ref)-log(loss), "log gain")
    a, b = span(loss), span(ref)
    quotients = [-v/w for v, w in product(d, b)]
    return intersect(span(gain), (1-a[1]/b[0], 1-a[0]/b[1]), (min(quotients), max(quotients)))


def interval(row, field, valid):
    lo, hi = [number(row, field+s, True) for s in ("_lo", "_hi")]
    need((valid and lo <= hi) or (not valid and isnan(lo) and isnan(hi)),
         f"Invalid bootstrap endpoints for {field}")
    # For individual log gains only a presence bit is available here.
    if not isinstance(valid, bool) and valid == 1:
        need(lo == hi, f"One draw cannot give distinct {field} percentiles")


def check_deletions(row, sequences, high_sequences, passed):
    # All five catalogues have at least two high sequences.
    same(row, dict(empty_deletions=0))
    survivors = count(row, "deletion_passes")
    need(survivors <= sequences, "Too many deletion passes")
    bounds = []
    for suffix, size in (("", sequences), ("_tail", high_sequences)):
        d, lo, hi = [number(row, p+"delta"+suffix) for p in ("", "best_", "worst_")]
        need(lo <= hi and lo-2.e-11 <= d <= hi+2.e-11 and sign(lo) <= sign(d) <= sign(hi),
             "Inconsistent deletion extrema")
        effect = number(row, "max_influence"+suffix)
        need(effect >= 0., "Negative sequence influence")
        close(effect, max(abs(lo-d), abs(hi-d)), "sequence influence")
        bit(row, "exact_recheck"+suffix)
        # The full change is a weighted mean of the nonempty deletion
        # changes. At an exact tie either all are zero or both signs occur.
        if d == 0.:
            need(lo == hi == 0. or lo < 0. < hi, "One-sided deletions at an exact tie")
        best, worst = (lo < 0., hi < 0.) if suffix else (lo <= 0., hi <= 0.)
        # For high error the extrema must already occur among omissions
        # of high sequences. The remaining omissions leave that error fixed.
        fixed = (sequences-size)*int(d < 0.)
        lower = size if worst else int(best)
        upper = size-int(not worst) if best else 0
        bounds.append((lower+fixed, upper+fixed))
    (a, b), (c, d) = bounds
    need(a+c-sequences <= survivors <= min(b, d), "Deletion count contradicts extrema")
    return int(passed and survivors == sequences)


def possible(row, name, n, threshold=0., higher=False, slack=0.):
    """Bounds on the number passing from two linearly interpolated quantiles.

    For percentile position i <= z <= j, the reported quantile lies between
    sorted values i and j. Zero counts as a win only for ordinary error.
    Printed ties at the positive thresholds may hide either exact sign.
    """
    low, high = 0, n
    if n:
        for suffix, q in (("_lo", 1), ("_hi", 39)):
            v = number(row, name+suffix)
            i, rem = divmod(q*(n-1), 40)
            zero = v == threshold == 0.
            if v < threshold-slack or (zero and (higher or name == "delta")):
                low = max(low, i+1)
            elif v > threshold+slack or zero:
                high = min(high, i+int(rem > 0))
    return (n-high, n-low) if higher else (low, high)


def rank_bounds(lo, hi, n):
    """Bounds on the sorted samples bracketing the 2.5% and 97.5% quantiles."""
    i, r = divmod(n-1, 40)
    j = i+int(r != 0)
    # For n >= 3, x[j] <= hi. From lo = x[i] + r/40*(x[j]-x[i])
    # obtain x[i] >= lo - spread. The upper bound follows by symmetry.
    # For n = 2 both interpolations involve the same two observations.
    spread = (hi-lo)*(r/(38 if n == 2 else 40-r))
    # Account for rounding of percentile positions and linear interpolation.
    pad = 5.e-11*max(1., abs(lo), abs(hi), abs(spread))
    lower = ((i, lo-spread-pad), (j, lo-pad), (n-1-i, hi-pad))
    upper = ((i, lo+pad), (n-1-j, hi+pad), (n-1-i, hi+spread+pad))
    return lower, upper


def paired_quantiles(row, g, logs):
    """Perfect predictions truncate the upper end of the finite log ranks."""
    if not logs:
        return True
    gl, gh = number(row, "gain_lo"), number(row, "gain_hi")
    ll, lh = number(row, "log_gain_lo"), number(row, "log_gain_hi")
    if (g == 1 and gl != gh) or (logs == 1 and ll != lh):
        return False
    lower, upper = rank_bounds(gl, gh, g)
    log_lower, log_upper = rank_bounds(ll, lh, logs)

    def transform(x):
        return -log1p(-x) if x < 1. else inf

    # On a common support, convexity gives a one-sided inequality for
    # linear interpolation. Equality of the transformed endpoints is unsafe.
    # The final two lower bounds and first two upper bounds are the
    # endpoints with numerical padding, in increasing percentile order.
    if g == logs and any(transform(x) > y for (_, x), (_, y) in zip(lower[1:], log_upper[:2])):
        return False
    return (all(transform(x) <= y for i, x in lower for j, y in log_upper if i <= j)
            and all(y <= transform(x) for i, y in log_lower for j, x in upper if i <= j))


def check_draws(row, draws, zero):
    empty = count(row, "empty_draws")
    valid = draws-empty
    need(valid >= 0, "Invalid empty-tail count")
    zeros = []
    for field in ("method", "reference"):
        v = count(row, "zero_"+field+"_draws")
        need(v <= valid and zero.setdefault(row[field], v) == v, "Zero-loss support changed")
        zeros.append(v)
    rates = [number(row, k, True) for k in ("boot_joint", "boot_protected_2pct", "boot_material")]
    if valid:
        need(1. >= rates[0] >= rates[1] >= rates[2] >= 0., "Bootstrap win rates disagree")
        for r in rates:
            need(round(r*valid)/valid == r, "Bootstrap support does not yield that rate")
    else:
        need(all(map(isnan, rates)), "Joint rate for an empty tail")
    interval(row, "delta", draws)
    interval(row, "delta_tail", valid)
    interval(row, "gain", valid-zeros[1])
    # The intersection of zero-loss draws is generally unavailable.
    present = not isnan(number(row, "log_gain_lo", True))
    need((not present or max(zeros) < valid) and (present or sum(zeros) >= valid),
         "Log-gain support impossible")
    interval(row, "log_gain", present)
    if not valid:
        return
    a, b = possible(row, "delta", draws)
    g = valid-zeros[1]
    if g:
        need(number(row, "gain_hi") <= 1., "Tail reduction over 100 percent")
    margins = []
    for rate, threshold in zip(rates, (0., .02, .05)):
        joint = round(rate*valid)
        low, high = possible(row, "gain", g, threshold, True)
        if threshold == 0.:
            lo, hi = possible(row, "delta_tail", valid)
            low, high = max(low, lo), min(high, hi)
        # The joint count is bounded by the overlap of the two pass sets.
        low, high = max(low, joint), min(high, joint+draws-a)
        need(joint <= b and low <= high, "Joint resampling frequency contradicts percentile limits")
        margins.append((-log1p(-threshold), low, high))

    # The exact overlap of the two sets of perfect draws is unpublished.
    max_perfect = possible(row, "gain", g, 1., True)[1]
    pos_lo, pos_hi = possible(row, "delta_tail", valid, higher=True)
    neg_lo, neg_hi = possible(row, "gain", g)

    def consistent(log_draws):
        # A positive error change means a negative finite log gain, or
        # a perfect reference and an imperfect candidate.
        perfect_ref = valid-zeros[0]-log_draws
        lo, hi = possible(row, "log_gain", log_draws)
        if max(lo, neg_lo, pos_lo-perfect_ref) > min(hi, neg_hi, pos_hi-perfect_ref):
            return False
        # Among draws with defined gain, only perfect method predictions
        # lack a finite log ratio. All such draws clear each tail threshold.
        perfect = g-log_draws
        if perfect > max_perfect:
            return False
        # The tail-pass sets shrink as the required gain increases. Removing
        # the same overall-pass set preserves nesting. Greedily carry the
        # largest possible number with a tail pass and an overall failure.
        failures = draws-a
        for rate, (threshold, low, high) in zip(rates, margins):
            slack = 8*ulp(threshold) if threshold else 0.
            lo, hi = possible(row, "log_gain", log_draws, threshold, True, slack)
            joint = round(rate*valid)
            failures = min(failures, min(high, hi+perfect)-joint)
            if max(low, lo+perfect)-joint > failures:
                return False
        return paired_quantiles(row, g, log_draws)

    choices = range(max(1, valid-sum(zeros)), valid-max(zeros)+1) if present else (0,)
    need(any(map(consistent, choices)), "Log-gain percentiles contradict bootstrap evidence")


def check_pair(row, scores, counts, proof, zero, unresolved):
    a, b = (scores[row[k]] for k in ("method", "reference"))
    left, right = number(a, "overall"), number(b, "overall")
    d, dh = number(row, "delta"), number(row, "delta_tail")
    # Each score and paired change was checked against an exact fold-wise
    # total. Allow the recorded maxima and a few ULPs for their subtractions.
    marginal = 2*number(proof, "max_score_error")
    if abs(left-right) > marginal:
        need(sign(d) == sign(left-right), "Overall sign contradicts marginal scores")
    error = marginal+number(proof, "max_delta_error")
    need(abs(d-(left-right)) <= error+4*(ulp(left)+ulp(right)+ulp(d)), "Wrong overall change")
    gain = check_gain(row, number(a, "tail"), number(b, "tail"))
    passed = d <= 0. and dh < 0.
    robust = check_deletions(row, count(counts, "sequences"), count(counts, "high_sequences"), passed)
    same(row, dict(passed=passed, robust=robust))
    for key, divisor in (("material", 20), ("protected_2pct", 50)):
        flag = bit(row, key)
        needed = int(passed and cutoff(gain, divisor, flag, unresolved))
        need(flag == needed, f"Inconsistent {key}")
    need(bit(row, "material") <= bit(row, "protected_2pct"), "Invalid threshold ordering")
    draws = count(counts, "draws")
    check_draws(row, draws, zero)
    for model in (row["method"], row["reference"]):
        if number(scores[model], "tail") == 0.:
            need(zero[model] == draws-count(row, "empty_draws"), "Nonzero resample of a perfect forecast")
    return gain


def shift_limits(row, field, metric, a, b, na, nb, *, add=False, common=None):
    """Test interval overlap for D = A - B or D = A + B on common finite draws.

    At most ceil(.025*(n-1)) observations can lie beyond a given endpoint.
    If D's lower endpoint exceeds A's upper minus B's lower, each such
    large D draw must be in one of the two exceptional tails. The same
    argument applies to -D. Marginal quantiles need no independence.
    """
    def exceptions(n):
        return (n+38)//40

    m = count(row, field+"_draws")
    if common is None:
        common = m
    if common <= exceptions(m)+exceptions(na)+exceptions(nb):
        return

    def possible_upper(x, y, z):
        # At least one draw must permit z <= x-y. For ordinary error a
        # near-cancelling shift may be replayed exactly after two approximate
        # changes. Their forward-error guards bound each unreplayed error
        # by its own magnitude. Use a conservative envelope here.
        if metric == "delta":
            x, y = x+abs(x), y-abs(y)
        if metric in ("log_gain", "log_gain_shift"):
            return z <= x-y+2.e-11*max(1., abs(x), abs(y))
        # The two high-error changes use integer numerators in every draw.
        # A printed tie in a nonzero ratio may obscure a minute positive gap.
        lower = span(z, exact_zero=False)[0]
        return lower <= span(x, exact_zero=False)[1]-span(y, exact_zero=False)[0]

    lo, hi = number(b, metric+"_lo"), number(b, metric+"_hi")
    if add:
        lo, hi = -hi, -lo
    ok = possible_upper(number(a, metric+"_hi"), lo, number(row, field+"_lo"))
    ok &= possible_upper(hi, number(a, metric+"_lo"), -number(row, field+"_hi"))
    need(ok, f"Impossible {field} percentiles given constituent comparisons")


def check_shift(row, key, pairs, gains, draws, zero, unresolved):
    left, right = key[:2], key[2:]
    a, b = pairs[left], pairs[right]
    close(number(row, "overall_shift"), number(a, "delta")-number(b, "delta"), "overall shift")
    absolute = difference(span(number(b, "delta_tail")), span(number(a, "delta_tail")))
    intersect(span(number(row, "abs_gain_shift")), absolute)
    gap = number(row, "gain_shift", True)
    log_gap = number(row, "log_gain_shift", True)
    growth = bit(row, "growth_2pt")
    if gains[left] is None or gains[right] is None:
        need(isnan(gap) and not growth and not bit(row, "nondecreasing"), "Undefined growth counted")
    else:
        bounds = intersect(span(gap), difference(gains[left], gains[right]))
        same(row, dict(nondecreasing=gap >= 0., growth_2pt=cutoff(bounds, 50, growth, unresolved)))
    x, y = number(a, "log_gain", True), number(b, "log_gain", True)
    if isnan(x) or isnan(y):
        need(isnan(log_gap), "Unavailable log shift")
    else:
        close(log_gap, x-y, "log shift")
        need(sign(log_gap) == sign(gap), "Log and relative shifts disagree")
    valid = draws-count(a, "empty_draws")
    for field, population, dependencies in (("overall_shift", draws, ()), ("abs_gain_shift", valid, ()),
                                            ("gain_shift", valid, (key[1], key[3])),
                                            ("log_gain_shift", valid, key)):
        missing = [zero[k] for k in dependencies]
        n = count(row, field+"_draws")
        need(population-sum(missing) <= n <= population-max(missing, default=0),
             f"Invalid resampled support for {field}")
        interval(row, field, n)
    g, logs = count(row, "gain_shift_draws"), count(row, "log_gain_shift_draws")
    need(g-zero[key[0]]-zero[key[2]] <= logs <= g, "Scarcity resample supports are not nested")
    shift_limits(row, "overall_shift", "delta", a, b, draws, draws)
    shift_limits(row, "abs_gain_shift", "delta_tail", b, a, valid, valid)
    shift_limits(row, "gain_shift", "gain", a, b, valid-zero[key[1]], valid-zero[key[3]])
    if logs:
        need(all(not isnan(number(p, "log_gain_lo", True)) for p in (a, b)),
             "Log shift needs both log gains")
        # Individual log supports are unknown. Upper bounds on their
        # sizes also upper-bound how many exceptions each can contain.
        shift_limits(row, "log_gain_shift", "log_gain", a, b,
                     valid-max(zero[k] for k in left), valid-max(zero[k] for k in right))
        # Log and relative changes have the same sign on common draws.
        for higher in (True, False):
            lo, hi = possible(row, "gain_shift", g, higher=higher)
            x, y = possible(row, "log_gain_shift", logs, higher=higher)
            need(max(lo-(g-logs), x) <= min(hi, y), "Inconsistent log-shift percentiles")


def linked_shifts(shifts, valid):
    """Quarter minus full also equals the sum via half or matched records."""
    for control, mid in product(CONTROL, ("half", "records")):
        pair = {b: (pilot(b, "pair"), pilot(b, control)) for b in SIZES}
        x, y, z = (shifts[pair[a]+pair[b]] for a, b in
                   (("quarter", mid), (mid, "full"), ("quarter", "full")))
        for field in ("gain_shift", "abs_gain_shift", "log_gain_shift"):
            a, b, c = (number(p, field, True) for p in (x, y, z))
            if all(map(isfinite, (a, b, c))):
                if field == "log_gain_shift":
                    close(c, a+b, "sum of log changes")
                else:
                    intersect(span(c), difference(span(a), span(-b)))
            # Each draw supports zero, one or all three differences. A draw
            # supporting two necessarily covers all three component effects.
            nx, ny, nz = (count(p, field+"_draws") for p in (x, y, z))
            common = max(0, (nx+ny+nz-valid+1)//2)
            need(common <= min(nx, ny, nz), f"Incompatible supports for linked {field}")
            shift_limits(z, field, field, x, y, nx, ny, add=True, common=common)


def mechanism(pairs, shifts, design):
    trees, neural, spread = design
    out = {}
    for name, template in TRACK.items():
        valid = trees if name in ("D", "mae") else neural
        edges = [pairs[template.format("pair"), template.format(k)] for k in CONTROL]
        signal = valid and all(bit(r, "protected_2pct") for r in edges)
        out[name+"_both"] = int(all(bit(r, "passed") for r in edges))
        out[name+"_mixed"] = int(valid)
        out[name+"_signal"] = int(signal)
        out[name+"_stable"] = int(signal and all(bit(r, "robust") for r in edges))
    growth, lower, records = [], [], []
    for k in CONTROL:
        keys = {b: (pilot(b, "pair"), pilot(b, k)) for b in SIZES}
        for b in SIZES:
            out[f"{b}_gain_vs_{k}"] = number(pairs[keys[b]], "gain", True)
        qh, hf, qf, qr = (shifts[keys[a]+keys[b]] for a, b in
                          (("quarter", "half"), ("half", "full"), ("quarter", "full"),
                           ("quarter", "records")))
        growth.extend((bit(qh, "nondecreasing"), bit(hf, "nondecreasing"), bit(qf, "growth_2pt"),
                       bit(pairs[keys["quarter"]], "passed")))
        lower.append(number(qf, "gain_shift_lo", True) > 0.)
        records.append(bit(qr, "nondecreasing"))
    return dict(out, scarcity_trend=int(all(growth)), scarcity_lower=int(all(growth+lower)),
                spread_increased=int(spread), scarcity_records=int(spread and all(growth+records)))


def cell(route, tag, seconds, support, scores, pairs, shifts, design):
    main = MAIN[route]
    base, primary = scores[TREE], scores[main]
    edges = {r: row for (m, r), row in pairs.items() if m == main}
    wins = {r for r, row in edges.items() if bit(row, "passed")}
    strong = {r for r, row in edges.items() if bit(row, "material")}
    stable = {r for r, row in edges.items() if bit(row, "robust")}
    controls = HIST | matched(route) | representations(route) | {RMSE, "A_X_D"}
    row = dict(tag=tag, seconds=seconds, candidate=main, n=count(support, "n"), high=count(support, "high"),
               high_sequences=count(support, "high_sequences"), overall=number(primary, "overall"),
               tail=number(primary, "tail"), misses=count(primary, "miss"),
               false_alarms=count(primary, "false_alarm"), tree_overall=number(base, "overall"),
               tree_tail=number(base, "tail"), tree_misses=count(base, "miss"),
               tree_false_alarms=count(base, "false_alarm"),
               max_cost=max(number(edges[k], "delta") for k in HIST),
               min_gain=min(number(edges[k], "gain") for k in HIST),
               historical=int(HIST <= wins), deleted=int(HIST <= stable), material=int(HIST <= strong),
               matched=int(matched(route) <= wins), representation=int(representations(route) <= wins),
               strict_controls=int(controls <= wins), vs_tree=int(TREE in wins),
               vs_rmse=int(RMSE in wins), vs_neural=int({"mix", "pool"} <= wins))
    if route == "A":
        row.update(mechanism(pairs, shifts, design))
    return row


def decision(route, rows):
    """Apply gates to sets of cases, preserving the paired inequalities."""
    need(set(rows) == CELLS, "All fifteen cells are required")

    def passes(field):
        return {key for key in rows if rows[key][field]}

    def breadth(field):
        return len({tag for tag, _ in passes(field)})

    result = {k: len(passes(k)) for k in PRIMARY}
    result["representation_catalogues"] = breadth("representation")
    strict = {"historical": 15, "material": 10, "matched": 9, "representation": 9,
              "representation_catalogues": 4}
    ready = all(result[k] >= n for k, n in strict.items())
    result["strict_screen"] = int(ready)
    if route == "A":
        for model in TRACK:
            prefix = model+"_"
            for key in ("both", "signal", "stable"):
                result[prefix+key] = len(passes(prefix+key))
            result[prefix+"catalogues"] = breadth(prefix+"signal")
            qualifies = result[prefix+"signal"] >= 9 and result[prefix+"stable"] >= 6
            result[prefix+"qualifies"] = int(qualifies and result[prefix+"catalogues"] >= 4)
        for key in ("scarcity_trend", "scarcity_lower", "scarcity_records"):
            result[key] = len(passes(key))
        result["scarcity_catalogues"] = breadth("scarcity_trend")
        result["scarcity_qualifies"] = int(result["scarcity_catalogues"] >= 4 and
                                           result["scarcity_trend"] >= 9 and
                                           min(result["scarcity_lower"], result["scarcity_records"]) >= 6)
        ready = ready and result["D_qualifies"]
    action = "replication_only" if ready else {"A": "switch_to_B", "B": "stop_models"}[route]
    return dict(result, route=route, advance=int(ready), decision=action)


def output_files(route):
    prefix = route.lower()
    yield f"seal_{prefix}.csv"
    yield f"{prefix}_cells.csv"
    yield f"{prefix}_decision.csv"
    for tag in CUT:
        for suffix in ("scores", "support", "pairs", "checks", "scarcity"):
            if route == "A" or suffix != "scarcity":
                yield f"{prefix}_{tag}_{suffix}.csv"


def load_tag(public, route, tag):
    methods, pairs, shifts = panel(route)
    base = f"{route.lower()}_{tag}_"
    for suffix, names, keys in (("support", (), [()]), ("checks", (), [()]),
                                ("scores", ("method",), [(x,) for x in methods]),
                                ("pairs", ("method", "reference"), pairs),
                                ("scarcity", SHIFT_KEYS, shifts)):
        path = public / (base+suffix+".csv")
        if not keys:
            need(not path.exists(), f"Unexpected {path}")
            yield suffix, {}
            continue
        expected = {(tag, t)+key for t, key in product(TIME, keys)}
        yield suffix, table(path, ("tag", "seconds")+names, expected)


def audit_case(route, tag, t, data, entered, baseline, shared, unresolved):
    design, _, old, support = baseline
    case = tag, t
    raw, proof = data["support"][case], data["checks"][case]
    check_support(raw, support[case])
    need(shared.setdefault(tag, raw | {"seconds": ""}) == raw | {"seconds": ""},
         "Support changed across deadlines or routes")

    def subset(name):
        return {k[2:]: v for k, v in data[name].items() if k[:2] == case}

    scores = {k: v for (k,), v in subset("scores").items()}
    pairs, shifts = subset("pairs"), subset("scarcity")
    same(proof, dict(n=count(raw, "n"), high=count(raw, "high"), methods=len(scores), folds=5,
                     comparisons=len(pairs), contrasts=len(shifts), changed_signs=0))
    check_scores(scores, raw, old[case])
    limit = 2.e-11*max(1., *(number(r, k) for r in scores.values() for k in ("overall", "tail")))
    for name in ("max_score_error", "max_delta_error"):
        need(0. <= number(proof, name) <= limit, f"Invalid verification gap in {name}")
    for name in OLD | PRIOR:
        key = tag, t, name
        need(shared.setdefault(key, scores[name]) == scores[name], f"Reused scores changed for {name}")
    gains, zero = {}, shared.setdefault(("zeros", tag, t), {})
    for k, row in pairs.items():
        try:
            gains[k] = check_pair(row, scores, raw, proof, zero, unresolved)
        except (KeyError, ValueError, ArithmeticError) as err:
            raise ValueError(f"{k} {err}") from err
        empty = count(row, "empty_draws")
        need(shared.setdefault(("empty", tag), empty) == empty, "Unpaired bootstrap support")
    for k, row in shifts.items():
        try:
            check_shift(row, k, pairs, gains, count(raw, "draws"), zero, unresolved)
        except (KeyError, ValueError, ArithmeticError) as err:
            raise ValueError(f"{k} {err}") from err
    if shifts:
        linked_shifts(shifts, count(raw, "draws")-shared["empty", tag])
    expected = cell(route, tag, t, raw, scores, pairs, shifts, design[tag])
    same(entered, expected, complete=True)
    return expected


def verify(route="A", root=Path("results"), *, seal_a=None, seal_b=None, aggregate_a=None, aggregate_b=None):
    """Audit the specified route, including its prerequisite decisions."""
    need(route in MAIN, "Choose A or B")
    need(route == "B" or (seal_b is None and aggregate_b is None), "B fingerprints require route B")
    root = Path(root)
    public = root / "wave"
    baseline = manifests(root)
    summaries, shared, seen, targets = {}, {}, set(), {}
    for label in ("A", "B")[:1 if route == "A" else 2]:
        want_seal, want_data = (seal_a, aggregate_a) if label == "A" else (seal_b, aggregate_b)
        if label == "B":
            need(summaries["A"]["decision"] == "switch_to_B", "A did not trigger B")
        aggregate = fingerprint(output_files(label), public)
        if want_data is not None:
            need(aggregate == want_data, f"Changed {label} result files")
        identity, outcome_ids, signed = seal(public, label, baseline[1], want_seal)
        need(not (seen & signed) and (not targets or targets == outcome_ids), "Route identity changed")
        targets, seen = outcome_ids, seen | signed
        recorded = table(public/f"{label.lower()}_cells.csv", ("tag", "seconds"), CELLS)
        rows, unresolved = {}, []
        for tag in CUT:
            data = dict(load_tag(public, label, tag))
            for t in TIME:
                try:
                    rows[tag, t] = audit_case(label, tag, t, data, recorded[tag, t], baseline,
                                              shared, unresolved)
                except (KeyError, ValueError, ArithmeticError) as err:
                    raise ValueError(f"{label} {tag} {t}s {err}") from err
        summary = decision(label, rows)
        saved = table(public/f"{label.lower()}_decision.csv", ("route",), {(label,)})
        same(saved[label,], summary, complete=True)
        need(aggregate == fingerprint(output_files(label), public), "Results changed during verification")
        n, p, c = (len(keys)*len(rows) for keys in panel(label))
        summaries[label] = dict(**summary, score_rows=n, pair_rows=p, contrast_rows=c,
                                seal_sha256=identity, aggregate_sha256=aggregate,
                                exact_flags_needed=len(unresolved))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=tuple(MAIN), help="B also checks A and its switch decision")
    parser.add_argument("--root", type=Path, default=Path("results"))
    for kind in ("seal", "aggregate"):
        for label in ("a", "b"):
            parser.add_argument(f"--{kind}-{label}", help="Optional externally recorded SHA-256")
    args = parser.parse_args()
    try:
        result = verify(**vars(args))
    except (OSError, ValueError, KeyError, ArithmeticError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
