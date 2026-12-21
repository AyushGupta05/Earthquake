import unittest

import numpy as np
import pandas as pd

from experiments.deadline import fit
from experiments.deadline_transfer import issue,evaluate,CANDIDATES
from experiments.forward_stats import summary,table
from experiments.replay import DURATIONS


class Transfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(842)
        n = 9
        y = np.array([1.,1.,4.,4.,4.,5.2,5.2,5.2,6.])
        cl = np.array([0,0,1,1,1,2,2,2,2])
        v = np.repeat(y[:,None],3,axis=1)
        a,b,r,s = np.clip(v+rng.normal(size=(4,n,3)),-1.,10.)
        g = .4
        q = a+g*(b-a)
        self.x = dict(mix=r,pool=s,eqdgr=b,P58=q,P58_anchor=a,P58_tilt=b,free15=s)
        self.rules = {d:fit(a[:,j],q[:,j],y,np.ones(n),cl,5.,d)[0]
                      for j,d in enumerate(DURATIONS)}
        self.m = dict(mag=y,weight=np.arange(1.,n+1),cluster=cl,event=np.r_[cl[:-1],3],
                      zero=np.zeros((n,3),bool),identical=np.zeros((n,3),bool),lag=np.ones(n),
                      shared=y>=5.,year=np.full(n,2025))

    def test_replay(self):
        x = self.x
        out,stats = issue(x,self.rules,.4)
        self.assertEqual(set(out),set(CANDIDATES))
        self.assertLessEqual(max(v["max_departure"] for v in stats),1.e-11)
        np.testing.assert_array_equal(out["P78"][:,2],x["P58"][:,2])
        for ref in ("pool","mix"):
            for cutoff in (3.95,4.,4.95,5.):
                for kind in ("safe","side"):
                    z = out[ref+"_"+kind]
                    np.testing.assert_array_equal(z>=cutoff,x[ref]>=cutoff)
            high = self.m["mag"]>=5.
            y = self.m["mag"][high,None]
            self.assertTrue((abs(out[ref+"_safe"][high]-y)<=abs(x[ref][high]-y)).all())
        with self.assertRaises(AssertionError):
            issue(x,self.rules,.3)
        with self.assertRaises(ValueError):
            issue(x,{**self.rules,1:self.rules[3]},.4)

    def test_transfer_matches_earlier_calculation(self):
        x = {**self.x,**issue(self.x,self.rules,.4)[0]}
        report,alerts = evaluate("nc",0,self.m,x,True)
        self.assertEqual(alerts.loc[alerts.method=="mix_side","flips"].sum(),0)
        s = table(summary("nc",0,self.m,x),5)
        for pop in ("all","clean"):
            for ref in ("mix","pool","eqdgr","free15"):
                for name in ("P58","P82"):
                    def subset(df):
                        mask = (df.population==pop)&(df.threshold==5)&(df.reference==ref)&(df.method==name)
                        return df[mask].set_index("seconds").sort_index()
                    a,b = subset(report),subset(s)
                    self.assertEqual(len(a),3)
                    for key in ("all_d","high_d","all_event_d","high_mae","all_effective",
                                "high_upper","point_pass","event_pass","leave_pass"):
                        pd.testing.assert_series_equal(a[key],b[key],check_exact=False,atol=1.e-13)
                    self.assertTrue(a.leave_pass.isna().all())
                    self.assertEqual(a.point_pass.isna().all(),pop=="clean")
