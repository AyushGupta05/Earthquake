import tempfile
from pathlib import Path
import unittest

import numpy as np

from experiments.forward_stats import summary,table,impacts
from experiments.forward_predict import verify_npz


class ForwardStats(unittest.TestCase):
    def setUp(self):
        self.meta = dict(mag=np.array([2.,2.,4.,5.,5.]),event=np.array([1,1,2,3,3]),
                weight=np.array([4.,4.,1.,1.,1.]),cluster=np.array([0,0,0,1,1]),
                year=np.array([2025,2025,2025,2024,2024]),source=np.array(["a","a","b","c","c"]),
                boundary=np.zeros(5,bool),repeated=np.zeros((5,3),bool),rate=np.full(5,100),
                shared=np.array([False,False,False,True,True]),
                lag=np.ones(5),zero=np.zeros((5,3),bool),identical=np.zeros((5,3),bool))
        target = np.tile(self.meta["mag"][:,None],(1,3))
        r = target-1.
        self.values = dict(mix=r,pool=r,eqdgr=target,P58=target)

    def test_leave_unidentified(self):
        out = summary("xx",0,self.meta,self.values)
        frame = table(out,5)
        a = frame.query("reference=='mix' & method=='P58' & seconds==1").set_index("population")
        self.assertTrue(a.loc["all","point_pass"])
        self.assertEqual(a.loc["all","high_events"],1)
        self.assertEqual(a.loc["all","all_d"],-1.)
        self.assertTrue(a.loc[["all","2024"],"leave_pass"].isna().all())
        self.assertTrue(a.loc[["clean","2025"],"point_pass"].isna().all())
        self.assertTrue(table(out,4).query(
                "reference=='mix' & method=='P58' & population=='all'").leave_pass.all())
        events,signals = impacts("xx",0,self.meta,self.values)
        self.assertEqual(len(events),12)
        self.assertEqual(signals.query("method=='P58' & threshold==5").gained_true.sum(),6)

    def test_weighting(self):
        self.values["P58"][:2]+=1.
        df = summary("xx",1,self.meta,self.values)
        row = df.query("method=='P58' & reference=='mix' & population=='all' & target=='all'").iloc[0]
        self.assertAlmostEqual(row.d,-3/11.)
        self.assertAlmostEqual(row.event_d,-2/3.)

    def test_cache_binding(self):
        with tempfile.TemporaryDirectory() as path:
            a = Path(path)
            np.savez(a/"a.npz",model="a0",data="b0",y=np.arange(3))
            np.testing.assert_array_equal(verify_npz(a,"a","b0","a0")["y"],np.arange(3))
            with self.assertRaises(ValueError):
                verify_npz(a,"a","b0","a1")
