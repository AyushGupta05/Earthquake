"""P144. Compare actual paired paths with their conflict constraints."""
import unittest
import numpy as np

from experiments.trim_gap import linked_witness,tracks,triples,check


class TestWholePaths(unittest.TestCase):
    def test_nearly_complete_separation(self):
        for k in (3,10,24):
            d = 2.**(-k)
            p,e = linked_witness(d)
            self.assertEqual(p.shape,(9,2))
            self.assertLess(max(p.max(),e.max()),3.)
            a,b,m = check(p,e)
            self.assertAlmostEqual(m,1.+17.*d)
            self.assertAlmostEqual(a*m,7.*d)
            self.assertAlmostEqual(b*m,1.+11.*d)
        self.assertGreater(b-a,.99999)

    def test_two_paths_cover_the_complete_graph(self):
        # Tracks have paths 0--1--2--3 and 2--0--3--1.
        t = .75*np.array([[0,1],[1,3],[2,0],[3,2]])
        a,b,m = check(*tracks(t))
        self.assertAlmostEqual(m*a,4.)
        self.assertAlmostEqual(m*b,6.)
        # Half-open intervals that just touch can coexist.
        self.assertEqual(check(*tracks([[0,0],[1,1]]))[:2],(0.,0.))

    def test_odd_coordinates(self):
        # The four even-parity triples form a fractional matching of size two.
        edges = [[0,0,0],[0,1,1],[1,0,1],[1,1,0]]
        a,b,m = check(*triples(edges))
        self.assertAlmostEqual(m*a,6.)
        self.assertAlmostEqual(m*b,9.)
        with self.assertRaises(ValueError):
            triples([[0,0]])
        with self.assertRaises(ValueError):
            linked_witness(.3)


if __name__ == "__main__":
    unittest.main()
