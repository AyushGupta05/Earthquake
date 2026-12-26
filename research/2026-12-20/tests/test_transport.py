import unittest
import numpy as np
import pandas as pd

from experiments.transport_data import names,static
from experiments.transport_predict import mass
from experiments.transport_stats import paired, summarize, BASES, METHODS


class Transfer(unittest.TestCase):
    def test_site(self):
        f = pd.DataFrame(dict(station_network_code=["AA","BB","BB"],station_code=["H","G","H"],
                        trace_unit=["1e-6m/s","1e-6m/s**2","1e-6m/s"],station_elevation_m=[1,400,np.nan],
                        station_depth_km=[.1,0,np.nan],station_instrument=["EL","HN","EH"]))
        self.assertEqual(names(f).map({"AA.H":1,"BB.G":0}).fillna(-1).tolist(),[1,0,-1])
        x = static(f)
        self.assertEqual(x.shape,(3,10))
        self.assertFalse(x[0,3:].any())
        np.testing.assert_allclose(x[1,:7],[1.,.4,0.,0.,0.,0.,1.])
        self.assertEqual(x[2,3],1.)
        self.assertTrue(np.isfinite(x).all())

    def test_no_future_input(self):
        with self.assertRaises(ValueError):
            mass(None,np.zeros((2,3,500)),np.zeros((2,10)),1)

    def test_survey(self):
        d = np.array([[.1,2.],[-.2,1.5],[-.1,-1.],[-1.,4.5]])
        w = np.array([8.,.2,3.,7.])
        g = np.array([9,9,1,42])
        z = paired(d,w,g)
        loo = np.stack([np.average(d[g!=k],axis=0,weights=w[g!=k]) for k in np.unique(g)])
        np.testing.assert_allclose(z.d,np.average(d,axis=0,weights=w))
        np.testing.assert_allclose(z.leave_max,loo.max(0))
        np.testing.assert_allclose(z.se,np.std(loo,axis=0)*np.sqrt(2))
        self.assertAlmostEqual(z.effective_clusters.iloc[0],w.sum()**2/(8.2**2+9+49))
        self.assertTrue(paired(d,w,np.ones(4)).se.isna().all())
        self.assertTrue(paired(d[:0],w[:0],g[:0]).d.isna().all())
        with self.assertRaises(ValueError):
            paired(d,-w,g)

    def test_empty_high_is_not_a_loss(self):
        meta = dict(mag=np.array([1.,2.,5.,5.5]),cluster=np.array([1,2,3,3]),
                event=np.arange(4),weight=np.array([2.,3.,1.,1.]),shared=np.array([0,0,1,1],bool),
                year=np.array([2014,2014,2015,2015]),identical=np.zeros((4,3),bool),
                lag=np.ones(4),zero=np.zeros((4,3),bool))
        pts = {key:np.zeros((4,3)) for key in (*BASES,*METHODS)}
        pts["P49"][:] = 1.
        frame = summarize("nc",0,meta,pts)
        q = frame.query("method=='P49' & seconds==1 & reference=='mix' & threshold==5").set_index("population")
        self.assertTrue(q.loc["all","point_pass"])
        self.assertTrue(pd.isna(q.loc["clean","point_pass"]))
        self.assertTrue(pd.isna(q.loc["all","leave_pass"]))
        self.assertAlmostEqual(q.loc["all","all_d"],-1.)
        self.assertEqual(q.loc["all","high_n"],2)
