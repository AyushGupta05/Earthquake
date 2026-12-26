import unittest
import numpy as np

from experiments.ordered_decision import OrderedDecision
from experiments.moment_audit import GROUPS
from experiments.replay import median


class OrderedDecisionTest(unittest.TestCase):
    def test_alarms_and_high_protection(self):
        rng = np.random.default_rng(1)
        static = rng.exponential(size=(30,101))
        ref = np.r_[np.linspace(-.55,9.55,25),3.94,3.95,4.99999,5.,7.]
        s = np.linspace(0.,1.,GROUPS)
        rule = OrderedDecision(5.,s)
        s[:] = 2.
        a = rule.points(ref,static)["P8"]
        for t in [3.95,5.]:
            np.testing.assert_array_equal(ref>=t,a>=t)
        for y in np.linspace(5.,10.,101):
            self.assertTrue((abs(a-y)<=abs(ref-y)).all())
        self.assertTrue((a>=ref).all() and (a>ref).any())

    def test_one_row(self):
        m = np.ones((5,101))
        q = np.arange(1,102,dtype=float)[None,:]*np.ones((5,1))
        rule = OrderedDecision(6.,np.ones(GROUPS))
        p = rule(m,q)
        np.testing.assert_allclose(p["mix"],median(m))
        for key,x in rule(m[:1],q[:1]).items():
            np.testing.assert_allclose(x[0],p[key][0])
        with self.assertRaises(ValueError):
            rule(m[:,None,:],q[:,None,:])
        with self.assertRaises(ValueError):
            rule(m,q*0)
        with self.assertRaises(ValueError):
            OrderedDecision(6.,np.ones(GROUPS-1))

    def test_ranked_table(self):
        m = np.ones((3,101))
        q = np.arange(1,102,dtype=float)[None,:]*np.ones((3,1))
        s = np.linspace(0.,1.,GROUPS)
        a = OrderedDecision(7.,s,"P10")(m,q)
        b = OrderedDecision(7.,s,"P8")(m,q)
        self.assertEqual(set(a),{"mix","P7","P10"})
        np.testing.assert_array_equal(a["P10"],b["P8"])
        with self.assertRaises(ValueError):
            OrderedDecision(7.,s,"unknown")
