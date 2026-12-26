import unittest
import numpy as np
import pandas as pd

from experiments import exchange_numeric
from experiments.menu_numeric import trial, direct
from experiments.menu_sampling import representatives, tables


class SamplingTest(unittest.TestCase):
    def test_systematic(self):
        labels = np.array([0,1,2,0,2,1,2])
        weights = np.array([1.,2.,2.,3.,1.,2.,1.])
        ans = list(representatives(labels,weights,1717))
        self.assertEqual(len(ans),4)
        used = np.zeros(len(labels))
        for index,w,other in ans:
            np.testing.assert_array_equal(np.sort(labels[index]),[0,1,2])
            np.testing.assert_array_equal(np.sort(other),[0,1,2])
            np.testing.assert_allclose(w,1.)
            used[index] += 1.
        np.testing.assert_array_equal(used,weights)
        for a,b in zip(ans,representatives(labels,weights,1717)):
            for x,y in zip(a,b):
                np.testing.assert_array_equal(x,y)

    def test_singletons(self):
        labels = np.array([1,0,2])
        weights = np.array([2.,1.,6.])
        a = list(representatives(labels,weights,[151,7]))
        self.assertEqual(len(a),1)
        ix,w,_ = a[0]
        np.testing.assert_allclose(w,weights[ix]/3.)
        for w in ([1,2],[1,0,3],[2,1,np.nan]):
            with self.assertRaises(ValueError):
                list(representatives(labels,w,7))

    def test_receive(self):
        y = np.array([4.,6.,5.,5.5])
        w = np.array([3.,1.,2.,2.])
        q = np.array([[2.,4.],[6.,7.],[5.,4.],[3.,4.]])
        direct_loss = (abs(q[:,0]-y)-abs(q[:,1]-y))
        truth = np.average([direct_loss,direct_loss*(y>=5.)],axis=1,weights=w)
        for seq in ([3,1,4,2],[1,1,2,2],[3,3,3,3]):
            z,_ = tables(y,seq,w,np.ones(4),np.ones(4),q,5.,[152,1])
            np.testing.assert_allclose(z["P150_observed"][:,1],truth,atol=1.e-12)
            self.assertTrue(all(np.all(v[:,0]==0.) for v in z.values()))
            if len(set(seq))==1:
                for v in z.values():
                    np.testing.assert_allclose(v[:,1],truth,atol=1.e-12)

    def test_shared_estimates(self):
        rng = np.random.default_rng(1614)
        n = 145
        x = [rng.uniform(size=(n,101)) for _ in range(3)]
        y = rng.normal(size=n)
        ids = np.arange(n)
        tr,va,te = np.split(ids,[56,110])
        samples = list(exchange_numeric.panels(ids[va],2301,3))[:2]
        for sign in (1,-1):
            args = (x,sign,.95,y,tr,va,te,ids,samples)
            z = list(exchange_numeric.trial(*args))
            p = list(trial(*args,2301,3))
            data = pd.DataFrame([obs for results,_ in p for obs in results])
            ref = data[~data.method.str.startswith("P150")].reset_index(drop=True)
            pd.testing.assert_frame_equal(pd.DataFrame(z),ref)
            self.assertEqual(len(data),2*len(z))

    def test_pair_counts(self):
        rows = []
        for name,mae,tail in (("P150",[2.,4.,2.],[.8,.3,np.nan]),
                              ("product",[3.,3.,5.],[.9,.3,np.nan])):
            for j,(x,y) in enumerate(zip(mae,tail)):
                rows.append(dict(method=name,mae=x,tail_mae=y,cut=.95,budget="32",
                                 calibration="all",direction="high",dataset=str(j),
                                 family=str(j),mse=1.,mse_high=2.))
        stats = direct(pd.DataFrame(rows)).set_index("reference")
        self.assertEqual(stats.loc["product","valid"],2)
        self.assertEqual(stats.loc["product","wins"],1)
        self.assertEqual(stats.loc["product","losses"],0)
