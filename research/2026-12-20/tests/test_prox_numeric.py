import unittest

import numpy as np
import pandas as pd

from experiments.prox_numeric import fit,inputs,summary,RANGE


class NumericTest(unittest.TestCase):
    def test_orientation(self):
        rng = np.random.default_rng(19)
        bank = {name:rng.random((18,101)) for name in ("reference","pool","homogeneous")}
        a,b = [inputs(bank,s,7.5) for s in (1,-1)]
        for k in bank:
            np.testing.assert_allclose(a[k]+b[k],10.)
        for p in (a,b):
            self.assertTrue((p["tilt"]>=p["pool"]-1.e-12).all())
        def issue(i):
            return fit(a["reference"][:12],a["tilt"][:12],np.arange(12.),np.arange(12),7.5,
                       a["reference"][i],a["tilt"][i])[0]
        one,group = issue(slice(12,13)),issue(slice(12,None))
        for k in group:
            self.assertAlmostEqual(one[k][0],group[k][0],places=11)

    def test_counts(self):
        z = pd.DataFrame(dict(y=[1.,4.,8.],reference=[.5,6.,7.],pool=[1.,6.,10.],
                     high=[False,False,True],cut=[8.]*3,eta=[1.]*3,beta=[.2]*3,
                     prior=[.75,6.,8.5]))
        m = summary(z,["reference","pool"]).iloc[-1]
        self.assertEqual(m.harmed,1)
        self.assertEqual(m.added,1)
        self.assertAlmostEqual(m.priced,1.5/RANGE)
        self.assertAlmostEqual(m.high,2./RANGE)
        self.assertAlmostEqual(m.mae,4./3./RANGE)
