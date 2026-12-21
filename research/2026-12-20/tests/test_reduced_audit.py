import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.reduced_audit import assignment_scores, raw_predictions
from experiments.triplet import ORDERS
from experiments.fresh_split import Assignment


class FakeNet:
    def load_state_dict(self,d):
        pass

    def eval(self):
        return self

    def to(self,device):
        return self


class Owner:
    y = valid = rb = torch.ones(8)
    def station(self,ids):
        return torch.zeros((8,4))


class TestReducedAudit(unittest.TestCase):
    def test_assignments(self):
        baseline = np.zeros((4,3))
        y = np.arange(3.,7.)
        d = dict(y=y,high=y>=5.)
        z = {"S"+s+suffix:baseline+.5 for s in ORDERS for suffix in
             ("","_half","_mean","_pool","_tilt","_anchor")}
        scores = assignment_scores("stead","pilot",d,z,{"mix":baseline})
        self.assertEqual(len(scores),6*6*3)
        self.assertEqual(scores.point_pass.sum(),18)
        np.testing.assert_array_equal(scores.d_MAE[scores.reference=="mix"],-.5)
        self.assertTrue((scores.high_n==2).all())

    def test_replay_checks(self):
        from pathlib import Path
        role = Assignment(0,1,np.arange(2),np.arange(2,5),np.ones(3),np.arange(5,8),3,2)
        v = np.ones((6,3,101),dtype="f4")
        mod = "experiments.reduced_audit."
        with (patch(mod+"artifact",return_value=(v,{"sha256":"x"})),
              patch(mod+"build",return_value=FakeNet()),patch(mod+"torch.load",return_value={}),
              patch(mod+"infer",return_value=v) as generate):
            result,audit = raw_predictions(Path("."),"toy",role,Owner(),"cpu")
            self.assertEqual(len(result),6)
            self.assertEqual(generate.call_count,6)
            self.assertEqual(len(audit),2)
            generate.return_value = v*2.
            with self.assertRaises(AssertionError):
                raw_predictions(Path("."),"toy",role,Owner(),"cpu")
