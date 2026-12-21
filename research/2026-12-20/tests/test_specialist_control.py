import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments import prox_audit


class Specialist(unittest.TestCase):
    def test_training_and_test_use_one_matched_specialist(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"geofon").mkdir()
            np.savez(root/"geofon/meta.npz",station=np.repeat("x",4),family=np.repeat("a",4))
            ctx = {"seq":np.arange(4),"fold":np.array([1,1,0,0])}
            role = SimpleNamespace(panel=np.array([1,0]),test=np.array([3,2]),testfold=0)
            e = np.arange(12.).reshape(4,3)
            held = (None,None,e[2:])
            train = (e[:2],None,e[:2],e[:2])
            ref = {"eqdgr":np.full_like(e,-1.)}
            def point(*args):
                return {"P58_anchor":args[1],"P58_tilt":args[1]}
            model = SimpleNamespace(epochs=dict.fromkeys((1,3,5),SimpleNamespace(estimate=point)),g=.4)
            z = np.zeros((4,3))
            with patch.object(prox_audit,"study_sample",return_value=(z,z)), \
                 patch.object(prox_audit,"motion",return_value=(z,None)), \
                 patch.object(prox_audit,"keys",return_value=z[:,0]), \
                 patch.object(prox_audit,"assignments",return_value=([role],None)), \
                 patch.object(prox_audit,"triplet",return_value=(train,held)), \
                 patch.object(prox_audit,"predictor",return_value=(model,"policy")):
                def records(extra):
                    return list(prox_audit.calibrated(root,root,"geofon","three-prefix",ctx,ref,extra))
                for j,(*_,values) in enumerate(records(True)):
                    np.testing.assert_array_equal(values[2],e[:2,j])
                    np.testing.assert_array_equal(values[3],e[2:,j])
                    self.assertFalse(np.any(values[3]==-1.))
                self.assertTrue(all(len(row[-1])==3 for row in records(False)))
