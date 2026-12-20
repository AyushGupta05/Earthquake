import unittest
import numpy as np

from experiments.compact_split import roles


class SplitCheck(unittest.TestCase):
    def test_train_calibrate_test(self):
        seq = np.repeat(np.arange(100),15)
        fold = seq%5
        y = np.where(seq%19==0,5.,1.)
        seen = np.zeros(len(y),int)
        for k,part,test,cal,ix,w in roles(fold,seq,y,5.):
            self.assertFalse(set(seq[cal])&set(seq[test]))
            self.assertTrue((fold[test]==k).all())
            self.assertTrue((fold[cal]==k).all())
            np.testing.assert_array_equal(cal,ix)
            self.assertEqual(w.sum(),len(ix))
            seen[test]+=1
        np.testing.assert_array_equal(seen,1)
        fold[0] = 1
        with self.assertRaises(ValueError):
            list(roles(fold,seq,y,5.))
