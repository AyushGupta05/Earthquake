import unittest

import numpy as np

from experiments.landmark import learn,audit_menu,block_split
from experiments.landmark_cut import build
from experiments.projection import UniformBins


class TestJointPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_fit(self):
        rng = np.random.default_rng(35)
        x = {"P15":rng.normal(size=(530,9))}
        f = UniformBins(rng.random(size=(530,101)))
        r = f.quantile(.5)
        group = np.arange(530)//5
        y = rng.normal(5.,2.,size=530)
        w = np.ones(len(r))
        model,policy,logs = learn(f,r,5.,x,y,w,group)
        self.assertTrue(len(logs)>8)
        z,free,ordered = policy.predict(f,model.predict(f,x)[0],r,5.,menus=True)
        self.assertTrue((z["P21_up"]>=r).all())
        self.assertTrue((z["P21_two"]>=r-.25).all())
        self.assertTrue((np.diff(ordered,axis=1)>=0.).all())
        for m in audit_menu(free,ordered,y,5.):
            if m["policy"]=="landmark":
                self.assertEqual(m["worse"],0)
                self.assertEqual(m["crossings"],0)
        self.assertEqual(np.unique(block_split(group)).size,3)
        for v in block_split(group).reshape(-1,5):
            self.assertEqual(len(set(v)),1)
        with self.assertRaises(ValueError):
            block_split(np.zeros(14))

    def test_isotonic_can_hurt(self):
        v = np.array([[9.,7.,6.,6.,6.,6.]])
        y = np.array([5.5])
        q = {z["policy"]:z for z in audit_menu(v,np.sort(v),y,5.)}
        self.assertEqual(q["landmark"]["worse"],0)
        self.assertEqual(q["isotonic"]["worse"],1)
        self.assertEqual(q["sort"]["worse"],1)

    def test_arithmetic_control(self):
        v = np.array([[3.,1.,2.,4.,5.,6.]])
        q = {z["policy"]:z for z in audit_menu(v,np.sort(v),np.array([2.]),5.)}
        self.assertAlmostEqual(q["isotonic"]["score"],9.)
        self.assertGreater(q["layer_isotonic"]["score"],9.)
