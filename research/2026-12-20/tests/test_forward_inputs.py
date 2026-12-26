import hashlib
import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import pyarrow as pa

from experiments.forward_inputs import selection,windows,view
from experiments.forward_release import acquire,read,verify


class ForwardInputs(unittest.TestCase):
    def test_sliced_crop(self):
        cube = np.arange(5*3*12288,dtype="f4").reshape(5,3,12288)
        data = pa.FixedSizeListArray.from_arrays(pa.FixedSizeListArray.from_arrays(
                    pa.array(cube.ravel()),12288),3)
        sel = view(data.slice(1,3))
        np.testing.assert_array_equal(sel,cube[1:4])
        starts = np.array([0,11788,4025])
        result = windows(sel,starts)
        for i,start in enumerate(starts):
            np.testing.assert_array_equal(result[i],cube[1+i,:,start:start+500])
        with self.assertRaises(ValueError):
            windows(sel,starts+1)

    def test_eligibility(self):
        f = pd.DataFrame(dict(event_type=["earthquake"]*9,event_magnitude=[-.5,9.5,4.,3.,2.,4.,5.,4.,10.],
                  component=["ENZ"]*9,unit=["micro m/s"]*9,p_phase_index=[0,11788,2,3,4,5,-1,11789,5],
                  p_phase_evaluation_mode=["manual"]*9))
        f.loc[1,"unit"] = "micro m/s^2"
        f.loc[2,"event_type"] = "quarry_blast"
        f.loc[3,"component"] = "NZ"
        f.loc[4,"p_phase_evaluation_mode"] = "automatic"
        f.loc[5,"unit"] = "counts"
        self.assertEqual(selection(f).tolist(),[True,True]+[False]*7)

    def test_offline_integrity(self):
        self.assertEqual(len(read()),40)
        with tempfile.TemporaryDirectory() as path:
            a = Path(path)/"a"
            a.write_bytes(b"abc")
            spec = {"bytes":3,"sha256":hashlib.sha256(b"abc").hexdigest()}
            self.assertEqual(acquire(a.parent,a.name,spec,True),a)
            for content in [b"abd",b"abcde"]:
                a.write_bytes(content)
                with self.assertRaises(ValueError):
                    verify(a,spec)
