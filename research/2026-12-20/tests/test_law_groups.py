from fractions import Fraction as F
import itertools
import unittest
import numpy as np

from experiments.law_construct import construct,law,weighted_median
from experiments.law_groups import Counter,minimum,cover
from experiments.menu_law import direct,reduced


class Groups(unittest.TestCase):
    def test_exact_construction(self):
        for k in (1,2,3,6,12,25):
            for cap in (F(101,100),2,20):
                s,a,b,c,choice = construct(k,cap)
                if k<=6:
                    for threshold in s:
                        masses = law(threshold,choice.items(),0,1)
                        self.assertEqual(weighted_median(masses,threshold,a),0)
        law(1,[(1,1),(9,1),(10,2)],0,2)
        law(1,[(1,0),(9,0)],0,2)
        with self.assertRaises(ValueError):
            law(1,[(1,2),(9,1)],0,2)

    def test_lp_lower_bound(self):
        for k in (1,2,3,4):
            s,a,b,c,choice = construct(k,20)
            price = np.array([(float(t),float(p)) for t in s for p in (a,*b,*c)])
            act = np.tile([float(choice[p]) for p in (a,*b,*c)],k)
            for eps in (0.,.2/k):
                self.assertEqual(minimum(act-eps,act+eps,price),k)
                self.assertAlmostEqual(reduced(act-eps,act+eps,price),
                                       direct(act-eps,act+eps,price),places=7)
            counts = Counter(price).evaluate(np.stack([act,act,act*0.]))
            np.testing.assert_array_equal(counts,[[k,k],[k,k],[1,1]])

    def test_partition_against_brute_force(self):
        rng = np.random.default_rng(87)
        for n in range(1,6):
            for _ in range(10):
                edges = rng.integers(1,2**n,10)
                edges = [int(e) for e in edges if int(e).bit_count()>1]
                def ok(s):
                    return not any(s&e==e for e in edges)
                for k in range(1,n+1):
                    if any(all(ok(sum(1<<i for i,t in enumerate(row) if t==j))
                               for j in range(k))
                           for row in itertools.product(range(k),repeat=n)):
                        break
                self.assertEqual(cover(n,ok),k)
        self.assertEqual(cover(4,lambda m: not m&1),-1)
        with self.assertRaises(ValueError):
            cover(17,bool)
