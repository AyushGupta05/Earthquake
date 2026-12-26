"""Independent numerical checks for the Gaussian training-strength proof."""
import csv
from fractions import Fraction as Q
from functools import lru_cache
import math
import unittest

import mpmath as mp
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr, roots_hermitenorm

from experiments import wave_gaussian as ga


def exact(x):
    return mp.mpf(x.numerator)/x.denominator


@lru_cache(maxsize=1024)
def direct(prior, shift, tilt=float(ga.LOG_TILT)):
    """Use the actual conditional Gaussian shift, independent of the rule."""
    def odds(x):
        def mix(y):
            return (1+prior)*math.exp(y/4)+(1-prior)*math.exp(-y/4)
        return math.exp(tilt+2.5*(x-1.25))*mix(x-2.5)/(99*mix(x))

    jump = brentq(lambda x: odds(x)-1, 2, 4)

    def integrand(x, high):
        prediction = 1 if x >= jump else (odds(x)-1)/20
        if high:
            loss = (abs(1-prediction)+abs(1.1-prediction))/2
        elif prediction <= 0:
            loss = 5*((prediction+.1)**2+prediction**2)
        else:
            loss = prediction+.05
        d = x-shift-2.5*high
        return loss*math.exp(-d*d/2)/math.sqrt(2*math.pi)

    body, tail = [quad(integrand, -13, 16, args=(h,), points=[jump],
                       epsabs=1e-12, epsrel=1e-12)[0] for h in (0, 1)]
    return .99*body+.01*tail, tail


def table():
    with ga.RESULT.open(encoding="ascii", newline="") as f:
        return {row["quantity"]: tuple(Q(row[key]) if row[key] else None
                                      for key in ("lower", "upper"))
                for row in csv.DictReader(f)}


class Gaussian(unittest.TestCase):
    def covered(self, band, value):
        self.assertLessEqual(exact(band.left()), value)
        self.assertGreaterEqual(exact(band.right()), value)

    def test_strength_cells(self):
        with mp.workdps(130):
            for strength in (ga.LOWER, ga.UPPER):
                s = exact(strength)
                cells = ga.bins(strength)
                self.assertEqual(len(cells), ga.PIECES+1)
                for i, cell in enumerate(cells):
                    x = exact(i*ga.LIMIT/ga.PIECES)
                    y = x+exact(ga.LIMIT/ga.PIECES) if i < ga.PIECES else mp.inf
                    # Sign-conditional probabilities, including the entire tail.
                    plus = mp.ncdf(y-s)-mp.ncdf(x-s)
                    minus = mp.ncdf(y+s)-mp.ncdf(x+s)
                    mass, moment = plus+minus, plus-minus
                    lo, hi = mp.tanh(s*x), mp.tanh(s*y)
                    self.covered(cell.mass, mass)
                    self.covered(cell.moment, moment)
                    self.covered(cell.low, lo)
                    self.covered(cell.high, hi)
                    left, right = cell.weights()
                    self.covered(left, (mass*hi-moment)/(hi-lo))
                    self.covered(right, (moment-mass*lo)/(hi-lo))
                    self.assertLessEqual(abs(exact(cell.action_mean())-moment/mass),
                                         exact(ga.ROUNDING))

    def test_conditional_law(self):
        for w in (Q(0), Q(7, 11), Q(1)):
            r, t = ga.risks(w)
            expected = [0., 0.]
            for sign in (-1, 1):
                for context in (-1, 1):
                    row = direct(float(w)*context, .25*sign*context)
                    for j, loss in enumerate(row):
                        expected[j] += (1+sign*float(w))*loss/4
            for bound, truth in zip((r, t), expected):
                self.assertLess(float(bound.left()), truth)
                self.assertGreater(float(bound.right()), truth)

    def test_upper_policy_in_each_population(self):
        result = table()
        s = float(ga.UPPER)
        for sign in (-1, 1):
            overall = tail = 0.
            for i, cell in enumerate(ga.bins(ga.UPPER)):
                x = float(i*ga.LIMIT/ga.PIECES)
                y = x+float(ga.LIMIT/ga.PIECES) if i < ga.PIECES else math.inf
                for direction in (-1, 1):
                    shift = direction*sign*s
                    prob = ndtr(y-shift)-ndtr(x-shift)
                    for context in (-1, 1):
                        w = direction*context*float(cell.action_mean())
                        r, t = direct(w, .25*sign*context)
                        overall += prob*r/2
                        tail += prob*t/2
            for value, name, limit in (
                (overall, "upper_policy_overall", "overall_limit"),
                (tail, "upper_policy_high", "high_limit"),
            ):
                self.assertLess(value, float(result[name][1]))
                self.assertLess(result[name][1], result[limit][0])

    def test_lower_direction_by_continuous_quadrature(self):
        # An independent floating-point check of the continuous optimal
        # weighted decision. The rigorous bound itself uses no quadrature
        # over G and does not rely on the accuracy of this calculation.
        x, weights = roots_hermitenorm(64)
        s = float(ga.LOWER)
        penalty = math.expm1(float(ga.LOG_TILT))/100
        total = 0.
        for context in (-1, 1):
            r0, t0 = direct(0., .25*context, 0.)
            for z, weight in zip(x, weights):
                w = context*math.tanh(s*(s+z))
                r, t = direct(w, .25*context)
                total += weight*(r-r0+penalty*(t-.95*t0))/(2*math.sqrt(2*math.pi))
        bound = table()["lower_weighted_excess"][0]
        self.assertGreater(bound, 0)
        self.assertGreater(total, float(bound))

    def test_certificate_inputs(self):
        for value in (Q(0), Q(-1), Q(11, 10), .55):
            with self.assertRaises(ValueError):
                ga.bins(value)
        for value in (Q(-1), Q(2), .5):
            with self.assertRaises(ValueError):
                ga.risks(value)
        with self.assertRaises(ArithmeticError):
            ga.nearby(ga.Bounds(0, ga.S))
        data = table()
        self.assertEqual(data["critical_strength"], (ga.LOWER, ga.UPPER))
        self.assertGreater(data["lower_minimax_excess"][0], 0)
        self.assertLess(data["upper_minimax_excess"][1], 0)
