import unittest

import numpy as np

from experiments.progress_rule import controls,forecast


class Progress(unittest.TestCase):
    def test_saturation_and_weights(self):
        a = np.array([1.,8.,3.])
        v = np.array([1.5,5.,3.])
        for d in (1,3,5):
            q = forecast(a,v,d)
            np.testing.assert_allclose(q,(1.-np.sqrt(d/5.))*a+np.sqrt(d/5.)*v,atol=1.e-14)
            np.testing.assert_equal(q,[forecast(x,z,d) for x,z in zip(a,v)])
        np.testing.assert_equal(forecast(a,v,5),v)
        for args in ((a,v,2),(a,v[:1],1),(a,np.array([1.,2.,np.nan]),3)):
            with self.assertRaises(ValueError):
                forecast(*args)

    def test_preserve_thresholds(self):
        a = np.array([3.,4.,6.,5.])
        v = np.array([9.,-1.,3.,6.])
        z = controls(5.,5,a,v,a,a,v,direct=v)
        for t in (4.,5.):
            np.testing.assert_equal(z["alarm"]>=t,a>=t)
        for k in ("direct","full","graph","first"):
            np.testing.assert_equal(z["time_direct" if k=="direct" else k],v)
        np.testing.assert_equal(z["tilt"],a)
        with self.assertRaises(ValueError):
            controls(5.,1,a,v,a,v,a,direct=a[1:])
