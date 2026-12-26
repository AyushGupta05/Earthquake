import unittest

import numpy as np
import torch

from experiments.knet_fit import BUDGET, roles, blocks


def panel():
    i = np.arange(80)
    return dict(event=i//2, cluster=i//2, period=i//28, year=2001+2*(i//28),
                fold=(i//2)%5, mag=np.where(i%10<2,6.,4.))


class TestSplit(unittest.TestCase):
    def test_full(self):
        m = panel()
        self.assertEqual((BUDGET.epochs, BUDGET.width, BUDGET.batch),(10,1.,1024))
        self.assertEqual(len(BUDGET.seeds)*5+len(BUDGET.more),27)
        time, = roles(m,"time")
        self.assertEqual((len(time.train),len(time.panel),len(time.test)),(28,28,24))
        np.testing.assert_array_equal(time.test,np.arange(56,80))
        rotate = roles(m,"rotate")
        self.assertEqual(len(rotate),5)
        self.assertTrue(all(q.calfold == (q.testfold+1)%5 for q in rotate))
        np.testing.assert_array_equal(np.sort(np.concatenate([q.test for q in rotate])),np.arange(80))

    def test_crossings(self):
        for key in ("event","cluster","year"):
            m = panel()
            m[key][0] = m[key][-1]
            with self.assertRaises(ValueError):
                roles(m,"time")
        m = panel()
        m["period"][:2] = -1
        self.assertEqual(roles(m,"time")[0].train.min(),2)

    def test_no_later_information(self):
        raw = np.random.default_rng(9).normal(size=(8,3,500)).astype("f4")
        for s in (1,3,5):
            x = raw.copy()
            x[:,:,s*100:] = 1.e32
            actual = blocks(x,s,lambda v:v)
            self.assertEqual(actual.shape,(8,3,s*100))
            self.assertTrue(torch.equal(actual,blocks(raw,s,lambda v:v)))
            self.assertLess(float(actual.mean(-1).abs().max()),1.e-6)


if __name__ == "__main__":
    unittest.main()
