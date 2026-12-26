import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from experiments.fresh_split import assign,BUDGETS
from experiments.fresh_fit import artifact,pin,token,write,Batches
from experiments.fresh_score import score
from experiments.replay_identity import file_id


class Splits(unittest.TestCase):
    def setUp(self):
        n = 200
        self.fold = np.repeat(np.arange(5),n//5)
        self.seq = np.arange(n)//4
        self.seq[self.fold==0] = 0
        self.seq[self.fold==1] = 10
        self.good = np.arange(n)%7!=2
        self.y = np.arange(n)%10

    def assignment(self,k):
        return assign(self.fold,self.seq,self.y,5,self.good,k,"pilot")

    def test_coverage_and_roles(self):
        splits = [self.assignment(k) for k in range(5)]
        self.assertEqual([q.calfold for q in splits],[2,2,3,4,2])
        np.testing.assert_array_equal(np.concatenate([s.test for s in splits]),np.arange(200))
        for q in splits:
            self.assertTrue(self.good[q.train].all() and self.good[q.panel].all())
            for a,b in ((q.train,q.panel),(q.train,q.test),(q.panel,q.test)):
                self.assertEqual(len(np.intersect1d(self.seq[a],self.seq[b])),0)
            self.assertAlmostEqual(q.weights.sum(),q.cal_size)
            np.testing.assert_array_equal(q.output(),np.r_[q.panel,q.test])
            self.assertEqual(q.describe(),self.assignment(q.testfold).describe())

    def test_held_labels_never_select_roles(self):
        q = self.assignment(3)
        self.y[q.test] = 20
        self.assertEqual(q.describe(),self.assignment(3).describe())
        self.y[q.train] = 10
        self.assertEqual(q.describe(),self.assignment(3).describe())

    def test_reject_wrong_sequence_and_sparse_calibration(self):
        self.seq[0] = self.seq[-1]
        with self.assertRaises(ValueError):
            self.assignment(3)
        self.seq = self.fold
        with self.assertRaises(ValueError):
            self.assignment(3)

    def test_tiny_run_is_not_a_comparison(self):
        self.assertTrue(BUDGETS["smoke"].subset>0)
        with self.assertRaises(ValueError):
            score("geofon","smoke",{},None,None)


class Authenticated(unittest.TestCase):
    def test_pin(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            uid = pin(root,{"seeds":(1,2)})
            self.assertEqual(uid,pin(root,{"seeds":[1,2]}))
            with self.assertRaises(ValueError):
                pin(root,{"seeds":[2,1]})

    def test_matching_fold_contents(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/"fold2"
            p.mkdir()
            uid = "model1"
            q = np.zeros((21,3,101),np.float32)
            q[:,:,40] = 1.
            np.save(p/"mix.npy",q)
            (p/"mix_5.pt").write_bytes(b"weights")
            info = dict(run=uid,label="mix",sha256=file_id(p/"mix.npy"),seeds=[5],
                        models={"5":dict(sha256=file_id(p/"mix_5.pt"),token=token([uid,2,"mix",5]))})
            write(p/"mix.json",info)
            self.assertEqual(json.loads((p/"mix.json").read_text()),info)
            z,_ = artifact(p,"mix",uid,21,[5])
            np.testing.assert_array_equal(z,q)
            with self.assertRaises(ValueError):
                artifact(p,"mix",uid,21,[3])
            with self.assertRaises(ValueError):
                artifact(p,"mix","model2",21,[5])
            other = p.with_name("fold3")
            p.rename(other)
            with self.assertRaises(ValueError):
                artifact(other,"mix",uid,21,[5])
            other.rename(p)
            (p/"mix_5.pt").write_bytes(b"other")
            with self.assertRaises(ValueError):
                artifact(p,"mix",uid,21,[5])

    def test_batch_stream(self):
        class Example:
            y = torch.tensor([1.,2.,3.])
            valid = torch.ones(3,dtype=torch.bool)
            rb = torch.tensor([0,1,1])
            def batch(self,ix,j,sta):
                return sta[ix],torch.full((len(ix),),j)
        b = Batches(Example(),"cpu")
        x,j = b.batch(torch.tensor([1,0]),2,torch.tensor([4.,5.,6.]))
        torch.testing.assert_close(x,torch.tensor([5.,4.]))
        torch.testing.assert_close(j,torch.tensor([2,2]))
