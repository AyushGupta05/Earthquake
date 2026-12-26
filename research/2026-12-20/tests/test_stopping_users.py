import unittest

import numpy as np

from experiments.stopping_users import evaluate,features,scores,apply,witness
from experiments.stop_policy import build


class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_weighted(self):
        target = np.array([4.,4.,4.,5.])
        events = np.array([10,10,10,100])
        ref = np.repeat(target[:,None],3,axis=1)
        scores = dict(flat=np.ones((4,2)))
        bank = dict(switch=ref+np.array([[2.,0.,0.]]*3+[[0.,3.,0.]]))
        policies = {}
        record,event = evaluate(target,events,ref,bank,scores,"all",policies)
        self.assertAlmostEqual(record["adaptive"],1.5)
        self.assertAlmostEqual(event["adaptive"],1.5)
        self.assertEqual(record["stop1"],4)
        self.assertEqual(event["stop3"],4)
        self.assertAlmostEqual(event["event_prophet"],2.5)
        self.assertEqual(len(policies),2)

    def test_path(self):
        target = np.zeros(3)
        events = np.ones(3)
        ref = np.ones((3,3))
        s = np.array([[0.,0.],[0.,1.],[1.,0.]])
        bank = dict(a=2.*np.eye(3)[::-1])
        rules = {}
        record,_ = evaluate(target,events,ref,bank,dict(x=s),"high",rules)
        self.assertEqual(record["adaptive"],1.)
        self.assertAlmostEqual(record["event_prophet"],-1/3)
        self.assertEqual(apply(rules["a_high_x_record"],s).tolist(),[2,1,0])

    def test_no_future(self):
        rng = np.random.default_rng(5)
        x = rng.uniform(size=(13,3,101))
        r = rng.uniform(size=(13,3))
        z = scores(r,*features(x,5))
        x[:,2,:] = np.nan
        r[:,2] = np.nan
        for key,v in scores(r,*features(x,5)).items():
            np.testing.assert_array_equal(z[key],v)
        self.assertEqual(len(z),5)

    def test_ties(self):
        q = np.arange(4)
        r = witness(q,q,np.array([0,1,1,5]))
        self.assertEqual(len(r),3)
        x = np.array([[-1,4],[0,4],[1,3],[2,2],[3,-3]])
        self.assertEqual(apply(r,x).tolist(),[2,2,1,2,0])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            features(np.ones((3,2,101)),5)
        with self.assertRaises(ValueError):
            evaluate(np.zeros(2),np.zeros(2),np.zeros((2,3)),{},{},"all",{})
