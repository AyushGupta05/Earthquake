import unittest
import numpy as np
from experiments.location_audit import assess


class Locations(unittest.TestCase):
    def test_reusable_source(self):
        alt = np.array([0.,1.,0.,0.])
        sta = alt+3
        a,b = assess(np.array([0,0,1,2]),np.array([0,0,1,2]),np.array([5.,5.,0.,1.]),5.,
                     sta,sta,alt*0.,alt*0.,alt,alt,np.array(["A","A","B","B"]),
                     np.array(["A0","A0","B1","B2"]))
        self.assertEqual(a["multi_by_event"],1)
        self.assertEqual(a["offset_over_5km"],1)
        self.assertEqual(a["sources_cross_fold"],1)
        self.assertEqual(a["timed_cross_fold"],0)
        self.assertEqual(b["events"],1)
        self.assertEqual(b["sources_cross_fold"],0)
