"""Cold replay, including decoupled role order and both branches."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from experiments import wave_replay as r


class Constant:
    def __init__(self, value, count=1):
        self.value = value
        self.count = count

    def predict(self, x, thread_count=1):
        return np.full((len(x), self.count), self.value) if self.count > 1 else np.full(len(x), self.value)


class Neural:
    def __init__(self, shift):
        self.shift = shift

    def predict(self, source, ids, j):
        return np.broadcast_to(np.asarray(ids, "f4")[:, None], (len(ids), 4))+self.shift+j


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.s = SimpleNamespace(e=np.array([2, 0, 4, 3]), block=np.array([2, 0, 1, 2]),
                                 p=np.array([6, 5]), t=np.array([1]))

    def test_order_all_roles(self):
        base = np.zeros((7, 54), "f4")
        base[:, 32] = np.arange(7)
        v = r.ws.View(1, base, np.empty((7, 0)), {})
        models = [r.wp.Encoder(Constant(k), .5, Constant(k-1, 2), np.zeros(2)) for k in range(3)]
        for batch in [1, 3, 4, 7]:
            z = r.embedding(v, self.s, models, batch)
            np.testing.assert_array_equal(z[:, 0], [1.5, -.5, .5, 1.5, .5, .5, .5])
            np.testing.assert_array_equal(z[:, 1]+z[:, 0], [2, 0, 4, 3, 6, 5, 1])
            np.testing.assert_array_equal(z[:, 2], np.asarray([1, 0, 0, 1, 1/3, 1/3, 1/3], "f4"))
        with self.assertRaises(ValueError):
            r.embedding(v, self.s, models[:2])

    def test_network_combinations(self):
        models = [Neural(2*k) for k in range(3)]
        z = r.neural_features(models, None, self.s, 1, "B")
        np.testing.assert_array_equal(z[:, 1], [7, 1, 7, 8, 9, 8, 4])
        single = r.neural_features([models[0]], None, self.s, 0, "A")
        np.testing.assert_array_equal(single[:, 0], [6, 5, 1])
        with self.assertRaises(ValueError):
            r.neural_features(models, None, self.s, 1, "A")

    def test_exact_prediction_headers(self):
        a = np.arange(5, dtype=float)
        r.exact(a, a.copy())
        for v in [a[::-1], a.astype("f4"), a[:, None], a+1.e-14]:
            with self.assertRaises(ArithmeticError):
                r.exact(a, v)

    def test_restored_catboost(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(80, 54)).astype("f4")
        y = rng.normal(size=80)
        view = r.ws.View(1, x, np.empty((80, 0)), {})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            m = r.wh.model("MAE", 4201, 6, 192, .08)
            m.fit(x[:60], y[:60])
            name = "model_pilot.cbm"
            m.save_model(str(root/name))
            arrays = dict(probe=r.wh.predict(m, x[60:]))
            payload = dict(states={name: None}, details=dict(width=54))
            self.assertEqual(r.replay_heads(root, view, np.arange(60, 80), "N_pair", None, arrays, payload), 20)
            arrays["probe"][0] += .01
            with self.assertRaises(ArithmeticError):
                r.replay_heads(root, view, np.arange(60, 80), "N_pair", None, arrays, payload)
            with self.assertRaises(ValueError):
                r.tree(root, "pilot", "MAE", 4202, 6, 192, .08)

    def test_match_all_keys(self):
        for route, sec in [("A", 1), ("A", 5), ("B", 3)]:
            names = list(r.seal.lanes(route, sec))
            pins = {a: "abc" for a in names}
            keys = dict(tag="geofon", fold=3, seconds=sec, n=10, route=route)
            states = sum(len(r.seal.model_files(a, 3, sec)) for a in names)
            row = dict(**keys, signed=r.ws.pin(pins), states=states, runs=len(pins))
            parts = []
            splits = {b: (30, 20) for b in r.wd.BUDGETS}
            expected = dict(scarcity=2880, network=3150, fallback=480, primary=0)
            for stage in r.STAGES[route]:
                group = {k: v for k, v in pins.items() if r.stage_for(k) == stage}
                n = sum(len(r.seal.model_files(a, 3, sec)) for a in group)
                reused = 20 if stage == "primary" else 0
                heads = dict(primary=23, network=6, fallback=10, scarcity=12)[stage]
                parts.append(dict(**keys, stage=stage, pins=group, states=n, features=expected[stage],
                                  forecasts=10*heads-reused, reused=reused))
            result = r.combine(row, parts, splits)
            self.assertEqual(result["states"], states)
            for change in [parts[1:], parts+parts, [dict(parts[0], forecasts=0)]+parts[1:],
                           [dict(parts[0], features=1)]+parts[1:]]:
                with self.assertRaises(ValueError):
                    r.combine(row, change, splits)
            with self.assertRaises(ValueError):
                r.combine(dict(row, signed="other"), parts, splits)


if __name__ == "__main__":
    unittest.main()
