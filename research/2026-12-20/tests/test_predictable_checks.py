import unittest

import numpy as np
import pandas as pd

from experiments.predictable_checks import exact, experiment


class PredictableEvidence(unittest.TestCase):
    def test_null(self):
        table = pd.DataFrame(exact())
        null = table[table.tilt==0.]
        good = null[null.method!="terminal"]
        self.assertEqual(len(good),30)
        self.assertGreaterEqual(good.slack.min(),-1.e-11)
        self.assertLess(good.bias.max(),1.e-11)
        self.assertGreater(null[null.method=="terminal"].bias.max(),1.e-3)
        self.assertTrue((good.excess <= 0.).all())

    def test_signed(self):
        for shift in (0.,.7,1.):
            a = pd.DataFrame(experiment(32,.5,shift,4000)).set_index("method")
            self.assertAlmostEqual(a.loc["model","risk"],(.5*shift)**2)
            self.assertAlmostEqual(a.loc["observed","relative"],1.-.5*shift**2,delta=.1)
            self.assertTrue(np.isfinite(a.risk).all())
            if not shift:
                self.assertAlmostEqual(a.loc["oracle","risk"],0.)
                self.assertAlmostEqual(a.loc["half","relative"],
                                       a.loc["observed","relative"]/4.,delta=1.e-12)
