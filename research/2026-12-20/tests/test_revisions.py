import itertools
import unittest

import numpy as np
from experiments.revisions import sensitivity


def brute(y,e,a,r,t,d):
    grids = []
    for i in np.unique(e):
        ix = e==i
        base = y[ix][0]
        grid = np.unique(np.r_[base-d,base+d,t,r[ix],a[ix],np.nextafter(t,-np.inf)])
        grids.append(grid[(grid>=base-d)&(grid<=base+d)])
    overall,tail = -np.inf,-np.inf
    for labels in itertools.product(*grids):
        z = np.array(labels)[e]
        diff = abs(a-z)-abs(r-z)
        overall = max(overall,diff.mean())
        if (z>=t).any():
            tail = max(tail,diff[z>=t].mean())
    return overall,tail


class EventRevisionTest(unittest.TestCase):
    def test_exact_event_and_optional_tail(self):
        rng = np.random.default_rng(371)
        e = np.array([0,0,0,1,1,2,2])
        for _ in range(24):
            y = rng.uniform(3.8,4.2,3)[e]
            r,a = rng.uniform(3.4,4.6,(2,len(y)))
            for alt in (a,np.maximum(a,r),r):
                for v in sensitivity(y,e,alt,r,4.,[.1,.45]):
                    x,z = brute(y,e,alt,r,4.,v["radius"])
                    self.assertAlmostEqual(v["worst_all"],x)
                    if np.isfinite(z):
                        self.assertAlmostEqual(v["worst_high"],z)
                    else:
                        self.assertTrue(np.isnan(v["worst_high"]))

    def test_no_inconsistent_event_labels(self):
        a = np.array([2.,3.])
        with self.assertRaises(ValueError):
            sensitivity(a,np.array([1,1]),a,a,3.,[0.])
