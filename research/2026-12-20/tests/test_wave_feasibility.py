"""Tests for prospective mean testing, with no forecast data."""
import math
import tempfile
import unittest
from fractions import Fraction as Q
from pathlib import Path

from experiments import wave_feasibility as wf


def exact(n, gain):
    # Spend size on the largest likelihood ratios first using rational masses.
    size, power = wf.ALPHA, Q(0)
    for k in range(n, -1, -1):
        take = min(size, Q(math.comb(n, k), 2**n))
        power += take * (1 + gain)**k * (1 - gain)**(n-k)
        size -= take
        if not size:
            return power
    raise ArithmeticError("Not enough null mass")


class TestFeasibility(unittest.TestCase):
    def test_exact_size_allocation(self):
        for n in (1, 2, 3, 4, 8, 11, 46, 103, 456):
            for gain in wf.GAINS:
                power = exact(n, gain)
                self.assertAlmostEqual(float(power), wf.guaranteed(n, gain), places=12)
                self.assertLessEqual(power, wf.ceiling(n, gain))
                self.assertGreaterEqual(power, wf.ALPHA)

    def test_ceiling_is_attained_by_point_alternative(self):
        for gain in wf.GAINS:
            null_mass = 1/(1+gain)
            # Mix an observation -gain with +1 to get a true null.
            self.assertEqual(-gain*null_mass + (1-null_mass), 0)
            for n in (1, 30, 57, 279, 456):
                spend = null_mass**n * wf.ceiling(n, gain)
                self.assertEqual(spend, min(null_mass**n, wf.ALPHA))

    def test_boundary_counts(self):
        for g, best, worst in zip(wf.GAINS, (279, 57, 30), (61824, 2471, 617)):
            for check, n in ((wf.ceiling, best), (wf.guaranteed, worst)):
                self.assertEqual(wf.first(check, g), n)
                self.assertLess(check(n-1, g), wf.TARGET)
                self.assertGreaterEqual(check(n, g), wf.TARGET)

    def test_unknown_scenarios_rejected(self):
        for n, g in ((0, wf.GAINS[0]), (True, wf.GAINS[0]), (131073, wf.GAINS[0]),
                     (5, Q(3, 4)), (5, float("nan"))):
            for f in (wf.guaranteed, wf.ceiling):
                with self.assertRaises(ValueError):
                    f(n, g)

    def test_counts_and_integrity(self):
        self.assertEqual(wf.support(), dict(chile=8, geofon=46, instance=11, stead=456, cwa=103))
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "fixed.csv"
            src.write_bytes(wf.SUPPORT.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                wf.support(src)
