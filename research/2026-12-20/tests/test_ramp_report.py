import unittest

import pandas as pd

from experiments.ramp_report import summarize


class Reporting(unittest.TestCase):
    def test_identical_inputs(self):
        base = dict(dataset="example",bank="one",split="test",seconds=1,fold=0,
            method="P73",n=6,crossed=2,all_prices=True,protected=9,worst=0.,average=0.,
            **{f"loss{i}":0. for i in range(9)},
            decisions=5,interior=1,moves=3,separate=2,separate_cut=2,bits=12)
        a = pd.DataFrame([base,dict(base,method="raw")])
        b = pd.DataFrame([base,dict(base,method="binary",worst=.1,average=.15001/9,
                                    loss2=.1,loss5=.05,loss7=.00001,protected=6,all_prices=False)])
        gates,prices = summarize(a,b)
        self.assertEqual(int(gates.internal.sum()),1)
        self.assertEqual(int(prices.p73_wins.sum()),1)
        self.assertEqual(int(prices.protected.sum()),1)
        self.assertEqual(int(prices.failures_1e4.sum()),1)
        self.assertEqual(int(prices.individual_failures_1e4.sum()),2)
        self.assertEqual(int(prices.individual_failures.sum()),3)
        with self.assertRaises(ValueError):
            summarize(a,b.iloc[[1]])
        with self.assertRaises(ValueError):
            summarize(pd.concat([a,a]),b)
