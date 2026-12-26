import unittest

import numpy as np

from experiments.event_audit import audit, replay
from experiments.event_interval import Curves
from experiments.label_panels import Panel, REFS, TARGET


class TestEvaluation(unittest.TestCase):
    def test_full_panel(self):
        y = np.array([2., 4.99, 5., 5., 5.3, 6., 6.], dtype=np.float32).astype(float)
        ev = np.array([11, 12, 13, 13, 15, 16, 16])
        rng = np.random.default_rng(257)
        bank = {k:y[:, None]+rng.normal(0., .2, (len(y), 3)) for k in (*REFS, TARGET)}
        p = Panel("toy", "toy", y, ev, ev, 5., bank)
        changes, radii = audit(p)
        self.assertEqual(len(radii), 54)
        self.assertEqual(changes.half_grid.sum(), 54)
        self.assertLess(changes.replay_error.max(), 1.e-12)
        self.assertEqual(set(radii.centers), {"decimal", "stored"})

    def test_replay_boundary(self):
        a, b = np.array([5., 6.]), np.array([4., 6.])
        c = Curves(a, b, [5., 6.], [0, 1], 5.)
        self.assertEqual(c.radius("moving")["status"], "immediate")
        z = c.worst(0., "moving", right=True)
        self.assertEqual(replay(c, z, a, b, 0., "moving", right=True)["events"], 1)
        with self.assertRaises(ValueError):
            replay(c, z, a, b, 0., "moving")
        z.labels[0] = 1.
        with self.assertRaises(ValueError):
            replay(c, z, a, b, 0., "moving", right=True)
