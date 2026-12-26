"""P143. Synthetic end-to-end replay, empty high strata, masks and independent MAE."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.fresh_split import Assignment
from experiments import mla_forecast as forecast, mla_score as score
from experiments.spectral import NAMES as SPECTRAL
from experiments.weak_motion import NAMES as MOTION


def sample():
    y = np.repeat([2.,3.,5.,5.7,6.,6.8],3)
    i = np.arange(len(y))
    extra = i>=12
    return dict(mag=y,station=i%5,event=i//3,cluster=np.where(extra,-1,i//3),
                expanded=i//3,period=np.where(extra,3,2),enlarged=i>=1,
                epi_km=np.where(i<6,100.,500.),family=np.where(i<8,"HN","BH"),
                typ=np.where(i<12,"ML","mb"),phase=np.where(i%2,"Pn","P"))


class TestUSGSScore(unittest.TestCase):
    def test_masks_and_misses(self):
        meta = sample()
        v = {k:z for k,z,_ in score.views(meta,False)}
        self.assertEqual([len(x["mag"]) for x in v.values()],[12,6,17])
        self.assertTrue((v["added"]["cluster"]>=0).all())
        a = np.ones(12)
        x = score.describe(a,a,v["primary"],6)
        self.assertEqual(x["high_n"],0)
        self.assertIsNone(x["point_pass"])
        self.assertTrue(np.isnan(x["d_high"]))
        self.assertEqual(score.inference("primary",v["primary"],{}),{})
        with self.assertRaises(ValueError):
            list(score.views(meta,True))
        with self.assertRaises(ValueError):
            with forecast.register(), forecast.register():
                pass
        self.assertNotIn(score.TAG,forecast.THRESHOLDS)

    def test_scalar_input(self):
        a = np.random.default_rng(169).normal(size=(3,3,100))
        f = np.array(["HN","HH","BH"])
        spec,motion = forecast.features(a,1,f)
        for i in range(len(f)):
            s,m = forecast.features(a[i:i+1],1,f[i:i+1])
            np.testing.assert_allclose(s[0],spec[i],rtol=1.e-6,atol=1.e-6)
            np.testing.assert_allclose(m[0],motion[i],rtol=1.e-6,atol=1.e-6)
        self.assertEqual(motion[:,-1].tolist(),[1.,0.,0.])
        with self.assertRaises(ValueError):
            forecast.features(a,3,f)
        with self.assertRaises(ValueError):
            forecast.features(a,1,np.full(3,"NA"))

    def test_recompute(self):
        meta = sample()
        r = np.full((18,3),4.25)
        out = {k:r.copy() for k in (*score.PRIMARY,*score.REFS)}
        out["P137"] += .1
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"data").mkdir()
            (root/"time").mkdir()
            np.savez(root/"data"/"meta.npz",**meta)
            np.savez(root/"time"/"forecasts.npz",rows=np.arange(18),**out)
            for name,part,mask in score.views(meta,False):
                results = score.points(name,part,{k:x[mask] for k,x in out.items()})
                score.publish(root/name,results)
                if name=="enlarged":
                    v = score.inference(name,part,{k:x[mask] for k,x in out.items()})
                    self.assertGreater(len(v["paired"]),0)
                    self.assertTrue(all(row["high_events"]==2 for row in v["ledger"]))
            data = score.verify(root,root,False)
            self.assertLess(max(a["max_abs"] for a in data),1.e-12)
            out["mix"][2] += .01
            np.savez(root/"time"/"forecasts.npz",rows=np.arange(18),**out)
            with self.assertRaises(ArithmeticError):
                score.verify(root,root,False)

    def test_no_high_training_panel(self):
        rng = np.random.default_rng(1421)
        n,m = 240,48
        ix = np.arange(n)
        role = Assignment(0,1,np.arange(n+m,n+m+10),ix,np.ones(n),
                          np.arange(n,n+m),n,10)
        local = (np.array([str(i%18)+"/HH" for i in range(n+m)]),
                 rng.normal(size=(n+m,5)).astype("f4"),
                 rng.normal(size=(n+m,3,len(SPECTRAL))).astype("f4"),
                 rng.normal(size=(n+m,3,len(MOTION))).astype("f4"))
        bank = {}
        for key in (*forecast.HEADS,"free15"):
            a = rng.uniform(.3,2.,(n+m,3,101))
            bank[key] = (a/a.sum(-1,keepdims=True)).astype("f4")
        y = rng.uniform(2.,5.75,n)
        with TemporaryDirectory() as temp, forecast.register(),threadpool_limits(1):
            cache = Path(temp)
            (cache/"fold0").mkdir()
            args = (cache,"dummy",role,local,bank)
            with self.assertRaisesRegex(ValueError,"Unaligned"):
                forecast.issue(*args,np.r_[y,7.],ix//6,ix//3)
            v,audit = forecast.issue(*args,y,ix//6,ix//3)
            self.assertEqual(audit["trim"][0]["high"],0)
            for k in ("P137","P137_site","P66"):
                np.testing.assert_array_equal(v[k],v["P58_anchor"])
            self.assertTrue(set((*score.PRIMARY,*score.REFS))<=set(v))
            self.assertTrue(all(a.shape==(m,3) and np.isfinite(a).all() for a in v.values()))


if __name__ == "__main__":
    unittest.main()
