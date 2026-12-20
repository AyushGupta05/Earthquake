import unittest
import numpy as np

from experiments.site_steps import steps


class TestSteps(unittest.TestCase):
    def test_signal_budget(self):
        p=np.array([2.,5.,1.2])
        x=p+.24
        a,b=np.full(3,.16),np.full(3,-.08)
        full=steps(p,x,0.,a,b,station=a)
        np.testing.assert_allclose(full["P45"],p+.04)
        np.testing.assert_allclose(full["P45_peer"],p+.10)
        np.testing.assert_allclose(full["P45_both"],p+.07)
        np.testing.assert_allclose(full["P45_station"],p+.10)
        np.testing.assert_allclose(full["P45_site"],p-.02)
        limited=steps(p,x,10.,a,b,True)
        np.testing.assert_allclose(limited["P45_three"],p+.10)
        np.testing.assert_allclose(limited["P45_three_label"],p)
        np.testing.assert_allclose(limited["P45_three_cont"],p+.07)

    def test_bad(self):
        with self.assertRaises(ValueError):
            steps([1.],[1.],1.,[.1],[.2])
        with self.assertRaises(ValueError):
            steps([1.],[1.],10.,[.1],[.2],station=[np.nan])


if __name__=="__main__":
    unittest.main()
