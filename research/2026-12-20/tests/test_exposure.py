import unittest

import numpy as np
import pandas as pd

from experiments.exposure import hierarchical_weights,matched_groups,sensor_side


class ExposureTest(unittest.TestCase):
    def test_weights(self):
        seq=np.array([8,8,8,11,8,8,8,8])
        event=np.array([5,5,2,1,5,9,9,9])
        station=np.array([0,2,0,0,0,2,2,2])
        w,n=hierarchical_weights(event,station,seq)
        self.assertEqual(n,dict(records=8,event_station=5,stations=2,events=4,sequences=2))
        self.assertAlmostEqual(w["event"][5],1/12)
        self.assertAlmostEqual(w["event_then_station"][4],1/16)
        self.assertAlmostEqual(w["event_then_station"][1],1/8)
        self.assertAlmostEqual(w["event_station"][0],1/10)
        self.assertAlmostEqual(w["event_station"][5],1/15)
        self.assertAlmostEqual(w["sequence_then_event_then_station"][3],.5)
        self.assertAlmostEqual(w["sequence_then_event_then_station"][0],1/24)
        self.assertAlmostEqual(w["stations"][1],1/8)
        seq[1]=7
        with self.assertRaises(ValueError):
            hierarchical_weights(event,station,seq)

    def test_sensors(self):
        frame=pd.DataFrame(dict(trace_channel=["HH","HL","HL","EH","HL","HL","HH","HL"],
                   station_location_code=[0,1,0,0,0,0,0,np.nan],
                   t_p=[0.,0.,0.,0.,1.,0.,1.,0.],
                   station_latitude_deg=[30.]*8,station_longitude_deg=[20.]*8,
                   station_elevation_m=[3.]*8))
        ids,gid,acc=matched_groups(frame,np.array([1,1,1,1,2,2,2,1]),np.arange(8)*0)
        np.testing.assert_array_equal(ids,[0,2,3,4,6])
        np.testing.assert_array_equal(gid,[0,0,0,1,1])
        np.testing.assert_array_equal(acc,[False,True,False,True,False])
        a,v=sensor_side(ids,gid,acc)
        np.testing.assert_allclose(a,[2.,4.])
        np.testing.assert_allclose(v,[1.5,6.])
        with self.assertRaises(ValueError):
            sensor_side(ids[:-1],gid[:-1],acc[:-1])

    def test_no_matches(self):
        frame=pd.DataFrame(dict(trace_channel=["HL"],station_location_code=[2],
                   t_p=[2.],station_latitude_deg=[30.],station_longitude_deg=[20.],
                   station_elevation_m=[3.]))
        ids,gid,acc=matched_groups(frame,np.array([1]),np.array([1]))
        self.assertEqual((len(ids),len(gid),len(acc)),(0,0,0))


if __name__=="__main__":
    unittest.main()
