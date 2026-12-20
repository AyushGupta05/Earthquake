import unittest
import numpy as np

from experiments.overlap import pairs, hash_prefixes, exact_matches
from experiments.residual import groups, tuned


class ControlTests(unittest.TestCase):
    def test_strict_window_boundaries(self):
        key = np.array([0,0,0,0,1,2,0])
        time = np.array([0,300,110,500,100,0,110])
        a,b = pairs(key,time,300)
        got = {tuple(sorted(ix)) for ix in zip(a,b)}
        want = {(i,j) for i in range(len(time)) for j in range(i+1,len(time))
                if key[i]==key[j] and abs(time[i]-time[j])<300}
        self.assertEqual(got,want)
        self.assertEqual(len(got),len(a))

    def test_duplicates_with_indirection(self):
        x = np.zeros((4,3,500),"f4")
        x[2,1,100] = 2.
        x[3,2,299] = 1.
        d,zero = hash_prefixes(x,np.array([2,0,3]),np.array([100.,100.,100.]))
        self.assertTrue(zero[:,0].all())
        self.assertEqual(zero[:,1:].sum(),2)
        for j in range(3):
            dup,cross = exact_matches(d[:,j],np.array([1,2,2]))
            self.assertEqual(cross.sum(),3 if j==0 else 0)
            self.assertEqual(dup.sum(),3 if j==0 else 0)

    def test_model_selection_does_not_use_trivial_gain(self):
        r = np.array([1.,1.,1.,1.])
        y = np.array([1.,1.,1.,2.])
        w = np.ones(len(y))
        bad = {"growth":np.ones(len(y))}
        good = {**bad,"selective":y-r}
        self.assertEqual(tuned(y,2.,w,r,bad,0.,False,False),("growth",0.))
        self.assertEqual(tuned(y,2.,w,r,good,0.,False,False),("selective",1.))
        g = np.arange(12)%5
        folds = groups(np.arange(12),7,g)
        for i in np.unique(g):
            self.assertEqual(len(np.unique(folds[g==i])),1)
        self.assertEqual(len(np.unique(folds)),3)
