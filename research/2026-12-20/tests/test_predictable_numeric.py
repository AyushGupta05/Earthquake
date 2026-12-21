import unittest
import numpy as np
import pandas as pd

from experiments import exchange_numeric as base
from experiments import menu_numeric as prior
from experiments.predictable_numeric import trial, direct, leave_out


class Replication(unittest.TestCase):
    def test_shared_gains(self):
        rng = np.random.default_rng(194)
        n = 152
        x = [rng.uniform(size=(n,101)) for _ in range(3)]
        y = rng.normal(size=n)
        tr,va,te = np.split(np.arange(n),[48,120])
        for group,sign in [(np.arange(n),1),(np.arange(n)//2,-1)]:
            samples = list(base.panels(group[va],2301,3))[:2]
            args = x,sign,.95,y,tr,va,te,group,samples,2301,3
            for (a,checks),(b,_) in zip(trial(*args),prior.trial(*args)):
                rows = pd.DataFrame(a)
                raw = rows[~rows.method.str.startswith("P153")].reset_index(drop=True)
                pd.testing.assert_frame_equal(pd.DataFrame(b),raw)
                self.assertEqual(len(rows),28)
                self.assertEqual(len(checks),2)
                self.assertLess(max(row["excess"] for row in checks),1.e-10)

    def test_paired(self):
        rows = []
        for key in ("P153","P145","P150","posterior","P145_observed",
                    "P153_plugin","P153_half"):
            for j,x in enumerate([1.,2.,3.]):
                for sign in ("low","high"):
                    z = x if key=="P153" else 2.
                    rows.append(dict(method=key,mae=z,tail_mae=z,cut=.95,budget="32",
                                     calibration="all",direction=sign,dataset=str(j),
                                     family=str(j),mse=z,mse_high=z,pass_both=z<2.))
        table = pd.DataFrame(rows)
        a = direct(table).set_index("reference")
        self.assertEqual(a.loc["P145","wins"],2)
        self.assertEqual(a.loc["P145","losses"],2)
        s = leave_out(table)
        self.assertEqual(len(s),18)
        self.assertTrue((s[s.omitted=="0"].d_mse==.5).all())
        self.assertTrue((s[s.omitted=="2"].d_mse==-.5).all())
