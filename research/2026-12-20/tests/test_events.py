import unittest
import numpy as np
import pandas as pd

from experiments.event_matches import possible


class MatchTests(unittest.TestCase):
    def test_dateline_and_no_match_outside_spatial_circle(self):
        a = pd.DataFrame(dict(lat=[0.,10.],lon=[179.99,10.],t=[0.,0.]))
        b = pd.DataFrame(dict(lat=[0.,10.04,10.],lon=[-179.99,10.04,10.],t=[1.,0.,2.]))
        left,right = possible(a,b,1.,5.)
        np.testing.assert_array_equal(left,[0])
        np.testing.assert_array_equal(right,[0])

    def test_only_cross_fold_within_catalogue(self):
        a = pd.DataFrame(dict(lat=[1.,1.,1.],lon=[5.,5.,5.],t=[10.,10.,11.],fold=[1,1,2]))
        i,j=possible(a,a,1.,5.)
        self.assertEqual(set(zip(i,j)),{(0,2),(1,2)})
