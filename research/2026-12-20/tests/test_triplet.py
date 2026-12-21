import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.replay import median
from experiments.triplet import aggregate,fit_three,layout,Three,FAMILIES,HOMOGENEOUS,ORDERS
from experiments.triplet_run import distance_grid,extract
from experiments.triplet_score import members,spread
from experiments.spectral import NAMES as SPECTRUM
from experiments.weak_motion import NAMES as MOTION


class Triplets(unittest.TestCase):
    def test_seeds(self):
        self.assertEqual(layout(ORDERS[0]),(("mix",0),("mixdgr",1),("eqdgr",2)))
        self.assertEqual(layout(HOMOGENEOUS),(("mix",0),("mix",1),("mix",2)))
        self.assertEqual(len(set(ORDERS)),6)
        for key in ORDERS:
            self.assertEqual({i for _,i in layout(key)},set(range(3)))
            self.assertEqual(tuple(h for h,_ in layout(key)),FAMILIES)
        with self.assertRaises(ValueError):
            layout("112")

    def test_distance_grid(self):
        self.assertEqual(distance_grid("geofon","archive"),"3.0")
        self.assertEqual(distance_grid("geofon","full"),"3.4")
        self.assertEqual(distance_grid("chile","pilot"),"3.0")

    def test_no_implicit_teacher(self):
        x = np.arange(5*3*101).reshape(5,3,101)
        bank = {k:x+v for v,k in enumerate(layout("012"))}
        whole = extract(bank,"012",slice(None))
        self.assertEqual(whole.shape,(5,3,3,101))
        single = extract(bank,"012",slice(2,4),1)
        np.testing.assert_array_equal(single,whole[2:4,1])
        with self.assertRaises(KeyError):
            extract(bank,"021",slice(None))
        p,r,e = aggregate(single)
        np.testing.assert_array_equal(p,x[2:4,1]+1)
        np.testing.assert_array_equal(r,median(x[2:4,1]))
        np.testing.assert_array_equal(e,median(x[2:4,1]+2))
        with self.assertRaises(ValueError):
            aggregate(single[:,:2])
        with self.assertRaises(ValueError):
            aggregate(np.zeros_like(single))

    def test_aggregate_losses(self):
        rows = []
        for d in (1,3,5):
            for m in ("P69","pool","P69_graph"):
                for a,key in enumerate(members(m)):
                    rows.append(dict(method=key,seconds=d,d_MAE=a-3.,d_tail=-.4))
        t = pd.DataFrame(rows)
        report = spread("geofon","archive",t)
        self.assertEqual(len(report),9)
        self.assertTrue((report.passes==4).all())
        self.assertTrue((report.mean_d_MAE==-.5).all())
        with self.assertRaises(ValueError):
            spread("geofon","archive",t.iloc[:-1])

    def test_fold_and_order_bound_to_policy(self):
        meta = dict(tag="chile",fold=0,order="102",protocol=69,width=6,g=.8,c=.3)
        with self.assertRaises(ValueError):
            Three.restore(meta,"chile",0,"012")
        with self.assertRaises(ValueError):
            Three.restore(meta,"chile",1,"102")

    def test_expert_disagreement_only_on_high_labels(self):
        rng = np.random.default_rng(69)
        n = 22
        y = np.r_[np.ones(n-2),6.,6.]
        rows = np.arange(n)
        data = rng.random((n,3,3,101)).astype("f4")
        data[-2:,:,:,80:] = 0.
        sta = rng.normal(size=(n,8))
        spec = rng.normal(size=(n,3,len(SPECTRUM)))
        motion = rng.normal(size=(n,3,len(MOTION)))
        def mock(t,p,*args):
            return {},np.full(n,3.)
        def run():
            with patch("experiments.triplet.fit_epoch",side_effect=mock):
                return fit_three("chile",1,"102",data,y,np.ones(n),rows,rows,rows,sta,spec,motion)
        a = run()
        self.assertEqual(a["c"],0.)
        data[:-2] *= rng.uniform(.1,2.,size=data[:-2].shape)
        self.assertEqual(a,run())
        data[-2:,:,2] = 0.
        data[-2:,:,2,0] = 1.
        self.assertEqual(run()["g"],0.)
