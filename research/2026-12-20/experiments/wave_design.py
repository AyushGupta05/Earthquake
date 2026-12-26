"""Frozen outer roles, nested scarcity interventions and pair controls."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments import fresh_split
from experiments.local_fit import digest_array
from experiments.metrics import metadata
from experiments.replay import THRESHOLDS
from experiments.replay_identity import file_id

SPLITS = {
    "chile": "b2012d13bb7c6d23a3854f24b3eee84ab20321dc6311000c38688bf7315ed645",
    "geofon": "29aeabc19e9f5096306e16eeecab055768cab59b11f340074a51cfd3787af730",
    "instance": "74972aa13c716e80fbcdb4421297f8c615bb1972fca173e9b3cb066f20fac128",
    "stead": "a4f9e79f91ca9044c50907781c5f52960bf68397ef38d98a54ef7d80f11a5ed2",
    "cwa": "f9bd028a64e8d3ae877f863d93b02a08b7ef239966cffae61e49fcfc4d632913",
}
ARMS = ("ordinary", "pair", "shuffled")
BUDGETS = ("full", "half", "quarter", "records")


def anchor(tag, fold):
    return 720000 + 1000 * list(SPLITS).index(tag) + 100 * fold


@dataclass(frozen=True)
class Dataset:
    tag: str
    y: np.ndarray
    fold: np.ndarray
    event: np.ndarray
    seq: np.ndarray
    station: np.ndarray
    good: np.ndarray
    roles: list

    @property
    def threshold(self):
        return THRESHOLDS[self.tag]


def dataset(root, tag):
    p = Path("results/fresh") / (tag + "_pilot_splits.csv")
    roles, table, good = fresh_split.prepare(root, tag, "pilot")
    if file_id(p) != SPLITS[tag] or table.to_csv(index=False) != p.read_text():
        raise ValueError(f"Changed pilot assignments for {tag}")
    y, fold, event, seq = metadata(root / tag, tag)
    with np.load(root / tag / "meta.npz") as z:
        station = z["station"]
    if station.shape != y.shape or station.dtype.kind not in "iu":
        raise ValueError("Need integer station identifiers")
    mapping = np.full(event.max()+1, -1, dtype=np.int64)
    mapping[event] = seq
    if not np.array_equal(seq, mapping[event]):
        raise ValueError("An event spans several sequences")
    return Dataset(tag, y.astype(float), fold, event, seq, station, good, roles)


def thin(seq, high, divisor, seed):
    """Keep a nested fraction of rare sequences, leaving other sequences intact."""
    seq, high = np.asarray(seq), np.asarray(high)
    if seq.ndim != 1 or seq.shape != high.shape or high.dtype != bool or divisor not in (1, 2, 4):
        raise ValueError("Invalid sequence thinning inputs")
    rare = np.random.default_rng(seed).permutation(np.unique(seq[high]))
    return ~np.isin(seq, rare[(len(rare)+divisor-1)//divisor:])


def match_records(seq, high, quarter, seed):
    """Same high and low counts as a quarter, spread high views across sequences."""
    if high.shape != seq.shape or quarter.shape != seq.shape or high.dtype != bool or quarter.dtype != bool:
        raise ValueError("Invalid record budget")
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(high), bool)
    n = int((high & quarter).sum())
    if n:
        ids = rng.permutation(np.flatnonzero(high))
        _, part = np.unique(seq[ids], return_inverse=True)
        order = np.argsort(part, kind="stable")
        start = np.cumsum(np.bincount(part)) - np.bincount(part)
        rank = np.empty(len(ids), dtype=int)
        rank[order] = np.arange(len(ids)) - start[part[order]]
        # Shuffle sequence order independently in each round.
        pick = np.lexsort((rng.permutation(len(ids)), rank))
        keep[ids[pick[:n]]] = True
    k = int((~high & quarter).sum())
    keep[rng.choice(np.flatnonzero(~high), k, replace=False)] = True
    if int(keep.sum()) != int(quarter.sum()) or int((high & keep).sum()) != n:
        raise ArithmeticError("Mismatched recording budget")
    return keep


def parts(seq, seed):
    """Greedy three-way balancing with random tie breaking on sequence sizes."""
    _, ix, counts = np.unique(seq, return_inverse=True, return_counts=True)
    if len(counts) < 3:
        raise ValueError("Need three independent fitting sequences")
    order = np.random.default_rng(seed).permutation(len(counts))
    groups = np.empty(len(counts), dtype=np.int8)
    sizes = np.zeros(3, dtype=int)
    for g in order[np.argsort(-counts[order], kind="stable")]:
        k = sizes.argmin()
        groups[g] = k
        sizes[k] += counts[g]
    return groups[ix]


@dataclass(frozen=True)
class Sample:
    seed: int
    budget: str
    e: np.ndarray
    p: np.ndarray
    t: np.ndarray
    weight: np.ndarray
    block: np.ndarray

    @property
    def train(self):
        return np.concatenate((self.e, self.p))

    @property
    def weights(self):
        return np.r_[np.ones(len(self.e)), self.weight]

    def hashes(self):
        return [digest_array(x) for x in (self.e, self.p, self.weight, self.t, self.block)]


def sample(data, f, budget):
    role = data.roles[f]
    seed = anchor(data.tag, f)
    divisor = dict(full=1, half=2, quarter=4, records=4)[budget]

    def select(ids, offset):
        seq = data.seq[ids]
        high = data.y[ids] >= data.threshold
        take = thin(seq, high, divisor, seed+offset)
        return match_records(seq, high, take, seed+offset+2) if budget == "records" else take

    e = role.train[select(role.train, 1)]
    mask = select(role.panel, 2)
    p = role.panel[mask]
    w = role.weights[mask]
    if min(len(e), len(p)) == 0 or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Missing or invalid training role")
    if (np.any(np.isin(data.fold[e], [f, role.calfold])) or np.any(data.fold[p] != role.calfold)
            or np.any(data.fold[role.test] != f) or not data.good[e].all() or not data.good[p].all()):
        raise ValueError("Cross-role contamination")
    return Sample(seed, budget, e, p, role.test, w/w.mean(), parts(data.seq[e], seed+5))


def distinct(ids, event, station):
    """Sort by earthquake, station and original row, taking one per visit."""
    if ids.ndim != 1 or not len(ids):
        raise ValueError("Empty fitting partition")
    x = ids[np.lexsort((ids, station[ids], event[ids]))]
    e, s = event[x], station[x]
    take = np.r_[True, (e[1:] != e[:-1]) | (s[1:] != s[:-1])]
    return x[take]


def count_pairs(counts):
    return int(np.sum(counts * (counts-1) // 2))


@dataclass(frozen=True)
class Groups:
    rows: np.ndarray
    counts: np.ndarray
    permuted: np.ndarray

    @property
    def group(self):
        return np.repeat(np.arange(len(self.counts)), self.counts)

    @property
    def weight(self):
        if not len(self.rows):
            return np.empty(0, dtype=float)
        return np.repeat((len(self.rows)/len(self.counts)) / self.counts, self.counts)

    def ids(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        return self.permuted if arm == "shuffled" else self.rows

    def audit(self, event):
        groups = self.group
        if not len(self.rows):
            return dict(rows=0, groups=0, moved=0, pairs=0, survived=0)
        # Count pairs in intersections of physical events and shuffled groups.
        _, overlap = np.unique(np.column_stack((groups, event[self.permuted])), axis=0,
                               return_counts=True)
        return dict(rows=len(self.rows), groups=len(self.counts),
                    moved=int(np.sum(event[self.rows] != event[self.permuted])),
                    pairs=count_pairs(self.counts), survived=count_pairs(overlap))



def exchange(rows, counts, station, band, seed):
    """Six random perfect-matching sweeps, rejecting a repeated station in a group."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(len(counts)), counts)
    groups = g.tolist()
    slots = station[rows].tolist()
    perm = rows.tolist()
    occupied = [set() for _ in counts]
    for i, u in zip(groups, slots, strict=True):
        occupied[i].add(u)
    strata = 2 * band + (counts[g] >= 3)
    for value in np.unique(strata):
        ix = np.flatnonzero(strata == value)
        if len(ix) < 2:
            continue
        for _ in range(6):
            order = rng.permutation(ix).tolist()
            for i, j in zip(order[::2], order[1::2]):
                u, v = groups[i], groups[j]
                if u == v:
                    continue
                a, b = slots[i], slots[j]
                if a != b:
                    if b in occupied[u] or a in occupied[v]:
                        continue
                    occupied[u].remove(a)
                    occupied[v].remove(b)
                    occupied[u].add(b)
                    occupied[v].add(a)
                    slots[i], slots[j] = b, a
                perm[i], perm[j] = perm[j], perm[i]
    return np.asarray(perm, dtype=rows.dtype)


def groups(data, ids, minimum, seed):
    if minimum not in (2, 3):
        raise ValueError("Use pair or triple eligibility")
    rows = distinct(ids, data.event, data.station)
    _, n = np.unique(data.event[rows], return_counts=True)
    rows = rows[np.repeat(n >= minimum, n)]
    counts = n[n >= minimum]

    def bands(ix):
        return np.floor(2. * (data.y[ix] - data.threshold)).astype(np.int64)

    perm = exchange(rows, counts, data.station, bands(rows), seed)
    plan = Groups(rows, counts, perm)
    if (not np.array_equal(np.sort(rows), np.sort(perm))
            or not np.array_equal(bands(perm), bands(rows))
            or len(np.unique(np.column_stack((plan.group, data.station[perm])), axis=0)) != len(rows)):
        raise ArithmeticError("Unmatched pairing control")
    return plan


def support(data, ids):
    visits = distinct(ids, data.event, data.station)
    _, inverse, counts = np.unique(data.event[visits], return_inverse=True, return_counts=True)
    high = ids[data.y[ids] >= data.threshold]
    values = data.y[visits]
    starts = np.cumsum(counts) - counts
    spread = np.maximum.reduceat(values, starts) - np.minimum.reduceat(values, starts)
    return dict(rows=len(ids), events=len(counts), sequences=len(np.unique(data.seq[ids])),
                high=len(high), high_events=len(np.unique(data.event[high])),
                high_seq=len(np.unique(data.seq[high])), distinct_rows=len(visits),
                paired=int(np.sum(counts[inverse] >= 2)), triples=int(np.sum(counts[inverse] >= 3)),
                disagree=int(np.sum(spread > 0.)), max_spread=float(spread.max()))


def plan(data, s):
    return {(k, m): groups(data, s.e[s.block == k], m, s.seed+10*(m-1)+k)
            for k in range(3) for m in (2, 3)}
