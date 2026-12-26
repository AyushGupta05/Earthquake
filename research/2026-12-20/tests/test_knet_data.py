import datetime as dt
import unittest

import numpy as np
import pandas as pd

from experiments.knet_data import check_headers, crop, decode, link, periods, table


def headers():
    t = dt.datetime(1999, 3, 4, 5, 6)
    rows = []
    for i in range(2):
        k = "STA%d" % i
        rows.append(dict(StationCode=k, EventName="9903040506", Year=1999,
            OriginTime=t, RecordTime=t, pTime=t+dt.timedelta(seconds=.1), p=i==0,
            pIndex=10 if i==0 else -1, Duration_s=6, SamplingRate_Hz=100,
            ScaleFactor=.5, PGA_gal=0., Magnitude=6., Latitude=40., Longitude=135., Depth_km=5.))
    h = pd.DataFrame(rows)
    return h.set_index(h.StationCode+h.EventName)


class TestSource(unittest.TestCase):
    def test_index(self):
        h = headers()
        self.assertEqual(check_headers(h)["missing_p"], 1)
        self.assertEqual(check_headers(h)["events_raw"], 1)
        h.iloc[1,h.columns.get_loc("Magnitude")] = 7.
        with self.assertRaises(ValueError):
            check_headers(h)
        h = headers()
        h.iloc[0,h.columns.get_loc("pIndex")] = 12
        with self.assertRaises(ValueError):
            check_headers(h)

    def test_rate_and_deadline(self):
        for hz in [100, 200]:
            x = np.arange(2000, dtype=float)
            a = crop(x, 17, hz)
            self.assertAlmostEqual(a[0], .17 if hz == 100 else .175)
            for seconds in [1, 3, 5]:
                y = x.copy()
                y[17+hz*seconds:] = np.nan
                y[:17] = np.nan
                np.testing.assert_array_equal(a[:100*seconds],crop(y,17,hz,seconds))
        for x, start, hz in [(x, -1, 100), (x,0,250), (x[:999],0,200)]:
            with self.assertRaises(ValueError):
                crop(x,start,hz)

    def test_channel_order_and_completeness(self):
        h = headers()
        fields = [dict(_id=k+"."+code,accelerogram=np.arange(600)+100*c)
                  for k in h.index for c,code in enumerate(["UD","NS","EW"])]
        wave, checks = decode(h, reversed(fields))
        self.assertEqual(wave.shape,(1,3,500))
        np.testing.assert_allclose(wave[0,:,0],[2.1,1.1,.1])
        self.assertEqual(checks["components"],6)
        # A different maximum and mean after the prefix never enter.
        fields[1]["accelerogram"][-1] *= 100000
        np.testing.assert_array_equal(wave,decode(h,fields)[0])
        for bad in (fields[:5], fields+[fields[0]]):
            with self.assertRaises(ValueError):
                decode(h,bad)
        fields[0]["accelerogram"] = fields[0]["accelerogram"]+.2
        with self.assertRaises(ValueError):
            decode(h,fields)

    def test_links_propagate_to_whole_sequences(self):
        rng = np.random.default_rng(19)
        a = rng.normal(size=(5,3,500)).astype("f4")
        e = pd.DataFrame(dict(cluster=[0,1,1,2,3]))
        a[1,:,:100] = a[0,:,:100]
        a[3] = a[2]
        seq, pairs = link(e,np.arange(len(a)),a)
        np.testing.assert_array_equal(seq,[0,0,0,0,3])
        self.assertEqual(pairs,{"1":2,"3":1,"5":1})
        years = np.array([1999,2003,2004,2005,2002])
        role = periods(years,seq)
        np.testing.assert_array_equal(role,[-1,-1,-1,2,0])
        counts = table(dict(period=role, fold=np.arange(5), event=np.arange(5),
                            mag=np.ones(5)*6, station=np.arange(5),cluster=seq))
        pick = counts.loc[counts.split.eq("period") & counts.role.eq("2005-06")]
        self.assertEqual(pick.set_index("threshold").rows.to_dict(),{0:1,5:1,6:1,7:0})


if __name__ == "__main__":
    unittest.main()
