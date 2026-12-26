import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.fresh_split import Assignment
from experiments.spectral import NAMES
from experiments.yardstick_audit import compare, fold_fit, OPTIONS, SCORES
from experiments.replay import median


class TestEvaluation(unittest.TestCase):
    def test_signs_and_ties(self):
        y = np.array([3.,4.,5.,6.])
        q = np.repeat(y[:,None],3,axis=1)
        alternative = q+1.
        alternative[2:] -= .5
        ctx = dict(y=y,ev=np.arange(4),high=y>=5)
        refs = dict(mix=q+2.,P58=q+1.)
        outputs = dict(P133=q,tied=q+1.,intermediate=alternative)
        score = compare("stead","pilot",ctx,refs,outputs)
        self.assertEqual(len(score),9)
        self.assertTrue(score.mix_pass.all())
        self.assertEqual(score.beats_P58.sum(),6)
        self.assertEqual(score.P58_wins.sum(),0)
        self.assertEqual(score.selected.sum(),3)
        self.assertEqual(score.loc[score.method=="P133","d_event_high"].mean(),-1.)

    def test_reordered_and_batched(self):
        n = 216
        rng = np.random.default_rng(66)
        def inputs(m):
            a = rng.random((m,3,101))
            return a,rng.uniform(1.,6.,(m,3)),rng.uniform(1.,6.,(m,3))
        local = tuple(rng.normal(size=shape) for shape in ((n,6),(n,3,len(NAMES)),(n,3,10)))
        ix = rng.permutation(n)
        role = Assignment(1,0,np.arange(n,n+100),ix[:-21],np.ones(n-21),ix[-21:],n-21,100)
        cal,te = inputs(n-21),inputs(21)
        y = rng.uniform(1.,6.,n-21)
        g = np.arange(n-21)//3
        with threadpool_limits(1):
            q,log = fold_fit("stead",role,cal,te,local,y,g,1,batch=7)
            self.assertEqual({row["method"] for row in log},set(OPTIONS))
            for k,v in zip(SCORES,(te[1],median(te[0]),te[2])):
                np.testing.assert_array_equal(q[k],v[:,1])
            with self.assertRaises(ValueError):
                fold_fit("stead",role,cal,te,local,y[:-2],g,1)
            self.assertTrue(all(len(a)==21 and np.isfinite(a).all() for a in q.values()))


if __name__ == "__main__":
    unittest.main()
