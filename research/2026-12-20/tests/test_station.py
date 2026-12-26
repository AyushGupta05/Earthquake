import json
from pathlib import Path
import unittest
import tempfile

import numpy as np

from experiments.station import Rules,check_input
from experiments.decision import load_decision
from experiments.screen import HEADS


class SingleStationTests(unittest.TestCase):
    def test_shapes_and_horizon(self):
        x=np.zeros((3,100))
        f,s=np.ones(3),np.ones(10)
        x.setflags(write=False)
        h,_,_=check_input(x,f,s,10,1)
        self.assertEqual(tuple(h.shape),(3,100))
        h[0,0]=17.
        self.assertEqual(x[0,0],0.)
        for wave,fac,st,d in [(x,f,s,3),(x,f,s,2),(np.zeros((3,500)),f,s,1),
                               (x,f[:1],s,1),(x,f,s[1:],1),(x+np.nan,f,s,1)]:
            with self.assertRaises(ValueError):
                check_input(wave,fac,st,10,d)

    @unittest.skipUnless(Path("results/station_geofon.json").exists(),"Generate station bundle first")
    def test_decision_file(self):
        path=Path("results/station_geofon.json")
        rng=np.random.default_rng(2297)
        for f in range(5):
            book=Rules(path,"geofon",f)
            for d in [1,3,5]:
                pm={k:rng.random((13,101))**3 for k in HEADS}
                ref=load_decision("results","geofon",f,d)(pm)
                here=book.correct(pm,d)
                for key in ref:
                    np.testing.assert_array_equal(ref[key],here[key])
                one=book.correct({k:v[3:4] for k,v in pm.items()},d)
                for key in here:
                    np.testing.assert_allclose(here[key][3],one[key][0],atol=1.e-11)
                for key in ["P11","P13","P5_margin_both"]:
                    self.assertTrue((here[key]>=here["mix"]).all())
                    for cut in [3.95,6.95,7.]:
                        self.assertTrue(((here[key]>=cut)==(here["mix"]>=cut)).all())
        for tag,f in [("chile",1),("geofon",5)]:
            with self.assertRaises(ValueError):
                Rules(path,tag,f)
        with tempfile.TemporaryDirectory() as tmp:
            obj=json.loads(path.read_text())
            obj["threshold"]=6
            p=Path(tmp)/"wrong.json"
            p.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                Rules(p,"geofon",2)


if __name__=="__main__":
    unittest.main()
