from itertools import product
from random import Random
import unittest

from experiments.class_audit import check,nonempty
from experiments.class_order import Law,classify,constant_path,corner_law,repair


class Conditions(unittest.TestCase):
    def test_two_failures(self):
        for C,expected in [([(0,0,0),(1,1,1),(0,1,0),(1,0,0)],"join"),
                           ([(0,1),(1,0),(1,1)],"meet"), ([(0,1),(1,2)],"constant")]:
            why,law = classify(C)
            self.assertEqual(why,expected)
            self.assertTrue(law.fails(C))
            with self.assertRaises(ValueError):
                repair(C,C[0],C[-1],law)

    def test_switches(self):
        grid = list(product([0,1],[0,3]))
        self.assertEqual([v for v,*_ in constant_path(grid)],[(0,0),(1,0),(1,3)])
        self.assertEqual(classify(grid)[0],"valid")
        with self.assertRaises(ValueError):
            corner_law(grid,grid[0],grid[-1],1)

    def test_all_binary_pairs(self):
        rows = [check(c,Random(76)) for c in nonempty([(0,1)]*2)]
        self.assertEqual(len(rows),15)
        self.assertGreater(sum(r["repairs"] for r in rows),0)

    def test_irregular_and_reflected(self):
        for C in [((1,-6,0),(2,-8,0),(2,-6,0)),((4,1),(1,11),(1,1)),
                  ((0,0),(0,2),(1,2),(5,7))]:
            check(C,Random(128))
        with self.assertRaises(ValueError):
            Law(((0,1,1),),((1,1,2),(2,1,1))).risks([(1,)])
        with self.assertRaises(ValueError):
            classify([(1,),(1,2)])
