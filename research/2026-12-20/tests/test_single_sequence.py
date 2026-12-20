import unittest
import numpy as np
from experiments.single_sequence import partitions
from experiments.signs import group_partition


class SingleSequence(unittest.TestCase):
    def test_other_folds_identical(self):
        f = np.repeat(np.arange(5),20)
        seq = np.arange(100)
        np.testing.assert_array_equal(partitions(f,seq),group_partition(f,seq))
        seq[f==0] = 0
        seq[f==1] = seq[f==1]//5
        out = partitions(f,seq)
        self.assertTrue(np.all(out[f<2]==-1))
        np.testing.assert_array_equal(out[f>=2],group_partition(f[f>=2],seq[f>=2]))
        seq[-1] = 0
        with self.assertRaises(ValueError):
            partitions(f,seq)
