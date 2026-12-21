import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from experiments.three_station import Station,recover
from experiments.replay import median


class Tiny:
    def __init__(self):
        self.seen = []

    def to(self,device):
        return self

    def __call__(self,x,a,b,z,d):
        self.seen.append((x.shape,z.clone(),d.clone()))
        return self

    def cdf(self,edges):
        return torch.sigmoid(edges[None] + self.seen[-1][1][:,:1])


class Policy:
    def correct(self,prob,d,station,spec,u,site):
        assert prob.shape==(1,3,101)
        return {"P69":median(prob[:,0])}


def fake():
    op = Station.__new__(Station)
    op.mean,op.std = torch.zeros(2),torch.ones(2)
    op.amplitude = lambda x:(x,x,x)
    op.edges = torch.arange(-5,97,dtype=torch.float32)/10.-.05
    op.nets = [Tiny() for _ in range(3)]
    op.policy = Policy()
    return op


class TestStation(unittest.TestCase):
    def test_counts(self):
        op = fake()
        v = np.random.default_rng(29).normal(size=(3,300))
        args = (v,np.ones(3),np.ones(2))
        z = op.forecast(*args,3,True)
        self.assertTrue(np.isfinite(z["P69"]))
        for net in op.nets:
            self.assertEqual(len(net.seen),1)
            self.assertEqual(net.seen[0][0],(1,3,300))
            self.assertEqual(net.seen[0][2].item(),1)
        for d,flag in ((1,True),(3,None)):
            with self.assertRaises(ValueError):
                op.forecast(*args,d,flag)

    def test_no_test_read(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            op = fake()
            role = SimpleNamespace(testfold=1,panel=np.arange(3),output=lambda:np.arange(7))
            args = SimpleNamespace(device="cpu",batch=2,scale="pilot")
            raw = torch.arange(14).reshape(7,2).float()
            mass = torch.diff(torch.sigmoid(op.edges[None]+raw[:3,:1]),dim=1)
            scores = np.repeat(median(mass.numpy())[:,None],3,axis=1)
            np.savez(folder/"members.npz",r=scores)
            def load(ix,d):
                self.assertLess(max(ix),3)
                return np.ones((len(ix),3,d*100))
            recover(op,role,args,raw,load,folder,torch.ones(7,3),"experiment")
            with np.load(folder/"single_mix.npz") as out:
                self.assertEqual(out["mass"].shape,(3,3,101))
                np.testing.assert_array_equal(out["ix"],role.panel)
            for net in op.nets[1:]:
                self.assertFalse(net.seen)
