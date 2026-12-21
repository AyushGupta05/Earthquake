"""P140/P141. Split and deadline integrity checks, including bridge cases."""
import unittest

import numpy as np
import pandas as pd

from experiments import mla_data as data
from experiments.mla_fit import roles


def panel():
    dates = ["201901"]*3+["202105"]*3+["202110"]*5
    n = len(dates)
    return pd.DataFrame(dict(source_id=["S"+str(i) for i in range(n)],
                 month=dates,time=np.arange(n)*1000.,station_network_code=["XX"]*n,
                 station_code=["A","B","C","B","E","A","F","G","H","G","J"],
                 station_latitude_deg=np.arange(n),station_longitude_deg=np.arange(n)+20.,
                 station_elevation_m=np.full(n,800.),trace_channel=["HH","HN","BH"]*3+["HH","HN"],
                 path_ep_distance_km=np.full(n,40.),source_depth_km=np.full(n,30.),
                 source_magnitude=[3.,4.,6.,5.,7.,3.,6.,7.,5.,3.,8.],phase=["P"]*n,
                 source_latitude_deg=np.full(n,5.),source_longitude_deg=np.full(n,-70.),
                 source_magnitude_type=["mb"]*n))


def singleton(h,fraction):
    return np.arange(len(h))


def arrays(n):
    rng = np.random.default_rng(63921)
    return [rng.normal(size=(n,3,s*100)).astype("f4") for s in data.DURATIONS]


class TestMlaData(unittest.TestCase):
    def test_stream(self):
        raw = np.random.default_rng(157).normal(size=(4,3,200))
        for s in (1,3,5):
            z = data.resample(raw,s)
            self.assertEqual(z.shape,(4,3,100*s))
            p = raw.copy()
            p[:,:,s*40:] = np.nan
            np.testing.assert_array_equal(z,data.resample(p,s))
            p[:,2,:s*40] = 0.
            self.assertTrue(np.all(data.resample(p,s)[:,0]==0.))
        with self.assertRaises(ValueError):
            data.resample(raw[:,:,:199],5)

    def test_identification(self):
        h = panel()
        h.loc[1,"source_id"] = "S0"
        with self.assertRaisesRegex(ValueError,"identifiers"):
            data.catalogue(h)
        h.loc[1,["time","source_magnitude"]] = [0.,3.]
        e,ix = data.catalogue(h)
        self.assertEqual(len(e),len(h)-1)
        self.assertEqual(ix[0],ix[1])
        self.assertEqual(e.records.iloc[0],2)

    def test_extension_does_not_change_training(self):
        h = panel()
        x = arrays(len(h))
        a,_ = data.metadata(h.iloc[:9],[z[:9] for z in x],9,singleton)
        b,_ = data.metadata(h,x,9,singleton)
        for key in a:
            np.testing.assert_array_equal(a[key],b[key][:9])
        for key in ("train","panel","weights"):
            np.testing.assert_array_equal(getattr(roles(a),key),getattr(roles(b),key))
        np.testing.assert_array_equal(roles(b).test,[6,7,8,9,10])
        self.assertTrue(np.all(b["hyp_km"]==50.))
        np.testing.assert_array_almost_equal(b["static"][1],[0.,1.,.8,1.,21.])
        self.assertEqual(b["station"][0],b["station"][5])
        self.assertEqual(len(data.counts(b)),20)
        h["path_ep_distance_km"] *= 3
        h["source_depth_km"] += 7.
        h["source_magnitude"] -= .2
        c,_ = data.metadata(h,x,9,singleton)
        np.testing.assert_array_equal(c["static"],b["static"])

    def test_primary_linked_secondary_bridge(self):
        h = panel()
        x = arrays(len(h))
        x[0][6] = x[0][0]
        x[1][9] = x[1][1]
        x[2][9] = x[2][7]
        b,stats = data.metadata(h,x,9,singleton)
        self.assertEqual(stats["bridge"],1)
        self.assertEqual(stats["blocked_extra"],1)
        np.testing.assert_array_equal(roles(b).train,[1,2])
        np.testing.assert_array_equal(roles(b).test,[6,7,8,10])
        np.testing.assert_array_equal(np.flatnonzero(b["enlarged"]),[6,8,10])
        self.assertEqual(b["cluster"][0],b["cluster"][6])
        self.assertNotEqual(b["cluster"][7],b["cluster"][1])
        self.assertEqual(b["expanded"][7],b["expanded"][1])
        b["enlarged"][7] = True
        with self.assertRaisesRegex(ValueError,"Enlarged"):
            roles(b)

    def test_shared_sequences_and_centered_duplicates(self):
        h = panel()
        z = arrays(len(h))
        z[0][0] = np.arange(100)
        z[0][6] = z[0][0]+42.
        def cluster(frame,fraction):
            ix = np.arange(len(frame))
            if len(frame)==9:
                ix[8] = ix[2]
            return ix
        _,s,e,_ = data.groups(h,z,9,cluster)
        self.assertEqual(s[2],s[8])
        self.assertEqual(e[2],e[8])
        self.assertEqual(e[0],e[6])

    def test_bad_roles(self):
        h = panel()
        z = arrays(len(h))
        b,_ = data.metadata(h,z,9,singleton)
        for key,value in (("cluster",1),("event",1),("month",201912),("mag",np.inf)):
            saved = b[key][7]
            b[key][7] = value
            with self.assertRaises(ValueError):
                roles(b)
            b[key][7] = saved
        h.loc[10,"month"] = "202105"
        with self.assertRaisesRegex(ValueError,"supplement"):
            data.metadata(h,z,9,singleton)


if __name__ == "__main__":
    unittest.main()
