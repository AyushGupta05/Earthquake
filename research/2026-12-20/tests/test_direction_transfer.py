import unittest
from math import isinf

import numpy as np

from experiments.direction_information import reverse_kl
from experiments.direction_transfer import (GRID, block_index, grid_cost, information_nats,
                                             loss_table, partitions, replay, score, select)


class TransferTests(unittest.TestCase):

    def test_divergence_on_signed_vectors(self):
        rng=np.random.default_rng(533)
        for k in (3,14,308,1031):
            for _ in range(40):
                x=rng.standard_normal(k)*10**rng.uniform(-5.,6.,k)
                x[0]=1.
                x[-1]=-np.sum(np.abs(x[:-1]))-.5
                d=reverse_kl(x)[0]*len(x)
                self.assertAlmostEqual(information_nats(x)/d,1.,places=8)
        self.assertTrue(isinf(information_nats(np.array([-2.,0.]))))
        with self.assertRaises(ValueError):
            information_nats(np.array([0.,0.]))

    def test_partitions(self):
        owner=np.repeat(np.arange(5),[4,5,3,11,7])
        repeat=list(partitions("a",owner,0))
        self.assertEqual(len(repeat),10)
        self.assertFalse(np.array_equal(repeat[-1][1],list(partitions("a",owner,1))[-1][1]))
        all_test=[]
        for a,b in repeat:
            self.assertEqual(len(set(owner[a])|set(owner[b])),1)
            self.assertFalse(set(a)&set(b))
            all_test+=b.tolist()
        self.assertEqual(sorted(all_test),list(range(len(owner))))
        with self.assertRaises(ValueError):
            block_index(np.array([1,2,1]),np.array([0,1,1]))
        train,test=next(partitions("x",np.zeros(7),0,True))
        self.assertEqual((train.tolist(),test.tolist()),([0,1,2],[3,4,5,6]))

    def test_singleton_folds_are_retained_without_label_access(self):
        n=np.array([[500,2],[10,1],[10,1],[10,1]])
        refs=np.repeat(n[:,None,:],3,axis=1).astype(float)
        c=np.repeat(n[:,None,:],len(GRID),axis=1).astype(float)
        c[:,1:]*=.8
        used,rows=replay("x",np.array([0,1,2,2]),0,False,c,refs,n,.05)
        np.testing.assert_array_equal(used,np.arange(4))
        for r in rows:
            self.assertEqual((r["calls"],r["fallback"],r["no_high"]),(4,2,2))
            self.assertEqual((r["n"],r["move_records"],r["high"],r["move_high"]),(530,20,5,2))

    def test_eligibility_and_tie_breaking(self):
        refs=np.full((5,3,2),10.)
        c=np.full((5,len(GRID),2),10.)
        # All selectors initially abstain, then choose the first tied action.
        np.testing.assert_array_equal(select(c,refs,0.),np.zeros(4))
        c[:,1:3,:]=[9.,9.8]
        np.testing.assert_array_equal(select(c,refs,.05),np.zeros(4))
        np.testing.assert_array_equal(select(c,refs,0.),np.ones(4))
        c[:,3,:]=[9.3,8.]
        np.testing.assert_array_equal(select(c,refs,.05),np.full(4,3))
        refs[:,1,1]=7.
        np.testing.assert_array_equal(select(c,refs,.05),np.zeros(4))
        refs[:,:,1]=0.
        c[:,:,1]=0.
        np.testing.assert_array_equal(select(c,refs,.05),np.zeros(4))

    def test_issued_actions_and_omission(self):
        rng=np.random.default_rng(33)
        y=rng.uniform(0.,10.,105)
        mask=y>6
        b,a=rng.random((2,105))*10.
        blocks=rng.permutation(105)%9
        ref=np.array([b,b/2,b*2])
        sets=grid_cost(y,mask,blocks,b,a)
        refs=loss_table(y,mask,blocks,ref)
        n=np.stack([np.bincount(blocks),np.bincount(blocks[mask],minlength=9)],axis=1)
        for _ in range(50):
            sel=rng.integers(len(GRID),size=9)
            report=score(sets[np.arange(9),sel],refs,n,sel)
            pred=b+(a-b)*GRID[sel[blocks]]
            observed=abs(pred-y)
            self.assertAlmostEqual(report["mae_high"],observed[mask].mean())
            self.assertAlmostEqual(report["mae"],observed.mean())
            def valid(keep):
                return all(observed[keep].mean()<=z[keep].mean() and
                           observed[keep&mask].mean()<z[keep&mask].mean() for z in abs(ref-y))
            self.assertEqual(report["joint"],valid(blocks>=0))
            self.assertEqual(report["deletion"],report["joint"] and
                             all(valid(blocks!=i) for i in range(9)))

    def test_no_high_in_selection_and_empty_omission(self):
        n=np.array([[10,0],[10,0],[10,0],[10,1]])
        refs=np.repeat(n[:,None,:],3,axis=1).astype(float)
        c=np.repeat(n[:,None,:],len(GRID),axis=1).astype(float)
        c[:,1:]*=.8
        used,rows=replay("x",np.zeros(4),0,True,c,refs,n,.05)
        self.assertEqual(list(used),[2,3])
        for r in rows:
            self.assertEqual((r["no_high"],r["fallback"],r["move_high"]),(1,1,0))
        more=score(c[:,1],refs,n,np.ones(4,dtype=int))
        self.assertTrue(more["joint"])
        self.assertFalse(more["deletion"])
