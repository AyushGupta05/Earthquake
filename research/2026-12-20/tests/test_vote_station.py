from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.vote_station import combine,fraction


class TestVoteStation(unittest.TestCase):
    def test_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"vote.csv"
            raw = "catalogue,fold,seconds,common,useful,length\n"
            raw += "".join(f"chile,0,{d},0.6666666666666666,4,6\n" for d in [1,3,5])
            file.write_text(raw)
            self.assertAlmostEqual(fraction(file,"chile",0),2/3)
            for name,k in (("geofon",0),("chile",1)):
                with self.assertRaises(ValueError):
                    fraction(file,name,k)
            file.write_text(raw.replace("4,6","2,6"))
            with self.assertRaises(ValueError):
                fraction(file,"chile",0)

    def test_one_and_many(self):
        samples = dict(P45_peer=np.array([3.,4.]),P36_binary_mean=np.array([6.,6.]))
        out = combine(samples,.5)
        np.testing.assert_allclose(out["P49"],[4.5,5.])
        for i in range(2):
            z = combine({x:float(q[i]) for x,q in samples.items()},.5)
            self.assertEqual(out["P49"][i],z["P49"])
        with self.assertRaises(ValueError):
            combine(samples,1.1)
