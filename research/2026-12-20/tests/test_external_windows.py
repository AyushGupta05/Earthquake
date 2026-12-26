import unittest

import numpy as np
import pandas as pd

from experiments.external_windows import selection


def frame(magnitude):
    return pd.DataFrame(dict(trace_name=[f"a{i}/x" for i in range(len(magnitude))],
        trace_sampling_rate_hz=100,trace_component_order="ENZ",trace_p_status="manual",
        trace_unit="1e-6m/s",trace_npts=12000,trace_p_arrival_sample=700,
        source_magnitude=magnitude))


class TestTransferWindows(unittest.TestCase):
    def test_draw(self):
        y = np.r_[np.ones(10000),[4.,5.,6.]]
        a,stats = selection(frame(y),"nc",2014)
        b,_ = selection(frame(y),"nc",2014)
        c,_ = selection(frame(y),"sc",2014)
        self.assertEqual(stats["high4"],3)
        self.assertEqual(stats["high5"],2)
        self.assertEqual(stats["sample"],8195)
        self.assertAlmostEqual(a.weight.sum(),len(y))
        self.assertEqual(a.weight.tail(3).sum(),3.)
        pd.testing.assert_frame_equal(a,b)
        self.assertFalse(a.equals(c))

    def test_filters(self):
        df = frame([4.,5.,6.,7.,8.])
        df.loc[0,"trace_p_status"] = "automatic"
        df.loc[1,"trace_component_order"] = "ZNE"
        df.loc[2,"trace_p_arrival_sample"] = 11501
        df.loc[3,"trace_p_arrival_sample"] = 11500
        a,stats = selection(df,"sc",2018)
        self.assertEqual(stats["eligible"],2)
        np.testing.assert_array_equal(a.source_magnitude,[7.,8.])
        df.loc[4,"trace_name"] = "a3/x"
        with self.assertRaises(ValueError):
            selection(df,"nc",2018)
