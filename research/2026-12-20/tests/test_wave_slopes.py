"""Check metadata authentication and negative-slope accounting without private inputs."""
import unittest

from experiments import wave_slopes as s


def make(sec=3):
    out = {}
    for name in ("positive", "signed"):
        lane = "B_"+name
        out[lane] = dict(identity=dict(tag="stead", fold=0, seconds=sec, lane=lane),
                         details=dict(n=4, min_slope=0.1 if name=="positive" else -0.25,
                                      max_slope=0.8, negative_slope=int(name=="signed")))
        if sec == 1:
            fit = "B_fit_"+name
            out[fit] = dict(identity=dict(tag="stead", fold=0, seconds=sec, lane=fit))
    return out


def pin(x):
    return s.digest({k: s.digest(v) for k, v in x.items()})


def run_cell(x, seconds=3, signature=None):
    return s.verify_cell(x, signature or pin(x), "stead", 0, seconds, 2, 4)


class Slopes(unittest.TestCase):
    def test_roles_are_pooled_once(self):
        for sec in (1, 3, 5):
            result = run_cell(make(sec), sec)
            self.assertEqual(result["positive"], (6, 0, 0.1, 0.8))
            self.assertEqual(result["signed"], (6, 1, -0.25, 0.8))

    def test_tamper_and_lane(self):
        x = make()
        sig = pin(x)
        x["B_signed"]["details"]["negative_slope"] = 2
        with self.assertRaisesRegex(ValueError, "changed metadata"):
            run_cell(x, signature=sig)
        x["B_signed"]["identity"]["fold"] = 1
        with self.assertRaisesRegex(ValueError, "identity"):
            run_cell(x)
        with self.assertRaisesRegex(ValueError, "lanes"):
            run_cell(make(1))

    def test_impossible_counts(self):
        for change in (dict(n=7), dict(negative_slope=0), dict(negative_slope=6),
                       dict(negative_slope=-1), dict(min_slope=-3), dict(max_slope=-1)):
            x = make()
            x["B_signed"]["details"].update(change)
            with self.assertRaises(ValueError):
                run_cell(x)
        x = make()
        x["B_positive"]["details"].update(min_slope=-0.001, negative_slope=1)
        with self.assertRaisesRegex(ValueError, "positive-arm"):
            run_cell(x)
