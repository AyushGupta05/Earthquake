"""Tiny training graphs, independent pair enumeration and rotation checks."""
from itertools import combinations
from types import SimpleNamespace
import unittest

import numpy as np

from experiments import wave_design as wd, wave_stations as stations, wave_support as support


def physical(counts):
    ids = np.arange(sum(counts))
    return wd.Groups(ids, np.array(counts, int), ids.copy())


class Stations(unittest.TestCase):
    def test_repeated_edges_indirect_links_and_high_pair_counts(self):
        # Physical components {1,2,3} and {4,5}, with 1 and 3 connected via 2.
        # The same eight visits in shuffled groups form one component.
        train = np.array([1, 2, 2, 3, 4, 5, 4, 5])
        group = wd.Groups(np.arange(8), np.full(4, 2), np.array([0, 4, 1, 5, 2, 6, 3, 7]))
        query = physical([5, 3, 3])
        data = SimpleNamespace(station=np.array([1, 3, 4, 5, 6, 2, 4, 5, 1, 3, 5]),
                               y=np.array([6, 5, 5, 4, 6, 5, 3, 4, 6, 7, 5]), threshold=5)
        for arm, components in (("pair", 2), ("shuffled", 1)):
            links, summary = stations.graph(train, group, arm)
            self.assertEqual(summary, dict(vertices=5, components=components, rank=5-components,
                                           largest=3 if arm == "pair" else 5))
            got = stations.transfer(data, query, links)
            self.assertEqual(got, dict(groups=3, pairs=16, seen=12, connected=4 if arm == "pair" else 12,
                                       high_groups=2, high_pairs=9, high_seen=6,
                                       high_connected=2 if arm == "pair" else 6))

    def test_graph_rank_and_query_counts_agree_with_enumeration(self):
        train = np.array([1, 2, 3, 3, 4, 7, 8, 9, 7, 9], dtype=np.uint64)+np.uint64(2**63)
        batch = physical([3, 2, 3, 2])
        contrasts = []
        for group in np.split(train, np.cumsum(batch.counts)[:-1]):
            contrasts += [np.eye(10)[int(a)-2**63]-np.eye(10)[int(b)-2**63]
                          for a, b in combinations(group, 2)]
        links, summary = stations.graph(train, batch, "pair")
        self.assertEqual(summary["rank"], np.linalg.matrix_rank(contrasts))
        query = physical([4, 4])
        st = np.array([1, 4, 5, 7, 3, 4, 8, 9], np.uint64)+np.uint64(2**63)
        data = SimpleNamespace(station=st, y=np.array([5., 5., 6., 6., 3., 6., 6., 6.]), threshold=5.)
        result = stations.transfer(data, query, links)
        for prefix, cut in (("", 0.), ("high_", 5.)):
            pairs = [(i, j) for i, j in combinations(query.rows, 2)
                     if query.group[i] == query.group[j] and min(data.y[i], data.y[j]) >= cut]
            seen = [(int(st[i]), int(st[j])) for i, j in pairs if int(st[i]) in links and int(st[j]) in links]
            connected = sum((a in train[:5]) == (b in train[:5]) for a, b in seen)
            self.assertEqual([result[prefix+k] for k in ("pairs", "seen", "connected")],
                             [len(pairs), len(seen), connected])

    def test_empty_graph_and_empty_query(self):
        a = np.array([1, 2, 3])
        links, summary = stations.graph(a, physical([]), "pair")
        self.assertEqual(links, {})
        self.assertFalse(any(summary.values()))
        data = SimpleNamespace(station=a, y=a, threshold=5)
        self.assertFalse(any(stations.transfer(data, physical([]), links).values()))
        result = stations.transfer(data, physical([3]), links)
        self.assertEqual((result["pairs"], result["seen"], result["connected"], result["high_pairs"]),
                         (3, 0, 0, 0))

    def test_rotation_and_frozen_plan_checks(self):
        # A duplicate station visit in the first part must disappear.
        st = np.array([1, 3, 4, 1, 1, 2, 2, 3, 4, 5, 4, 5, 2, 4, 5])
        ev = np.repeat(np.arange(6), [4, 2, 2, 2, 2, 3])
        data = SimpleNamespace(station=st, event=ev, seq=ev.copy(), threshold=5.,
                               y=np.where(ev == 5, 3., 5.))
        s = SimpleNamespace(e=np.arange(len(st)), block=np.repeat([0, 1, 2], [4, 8, 3]), seed=73)
        plan = wd.plan(data, s)
        expected = {}
        for name, m in (("center", 2), ("distance", 3)):
            info = support.audit_plan(data, s, [plan[k, m] for k in range(3)])
            expected[name] = {k: str(v) for k, v in info.items()}
        rows = stations.rotations(data, s, plan, expected)
        self.assertEqual(len(rows), 6)
        one, two, three = rows[::2]
        self.assertEqual((one["vertices"], one["components"], one["held_high_pairs"],
                          one["held_high_connected"], one["distance_high_pairs"]), (5, 2, 3, 1, 0))
        self.assertEqual((two["held_pairs"], two["distance_high_pairs"], three["distance_pairs"]),
                         (0, 3, 0))
        expected["distance"]["assignment"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Changed physical"):
            stations.rotations(data, s, plan, expected)
        data.seq[4] = data.seq[0]
        with self.assertRaisesRegex(ValueError, "sequence"):
            stations.rotations(data, s, plan, expected)
