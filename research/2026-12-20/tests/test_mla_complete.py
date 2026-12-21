"""P142. The original selection and later rows must survive the extension."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import mla_complete as allset
from experiments.replay_identity import file_id


class TestComplete(unittest.TestCase):
    def test_extend_then_verify(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            pins = base/"all"
            (base/"windows.json").write_text("{}")
            (base/"supplement.json").write_text('{"202107":{"test":1}}')
            calls = []
            def take(raw,m,expected,offline,extra):
                calls.append((m,expected,offline,extra))
                return dict(test=int(m=="202107"))
            with patch.object(allset,"MONTHS",("202101","202107")),patch.object(allset,"acquire",take):
                allset.remaining(base,base,pins,1,True)
                self.assertEqual(calls,[("202101",None,False,True),
                                        ("202107",dict(test=1),True,True)])
                allset.remaining(base,base,pins,1,False,True)
                self.assertTrue(all(item[2] for item in calls[-2:]))
                with self.assertRaises(ValueError):
                    allset.remaining(base,base,pins,1,True)
                (base/"supplement.json").write_text('{"202107":{"test":0}}')
                with self.assertRaisesRegex(ValueError,"changed"):
                    allset.remaining(base,base,pins,1,False)

    def test_blocks_are_disjoint_and_complete(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i,kind in enumerate(("windows","supplement")):
                (root/kind).mkdir()
                a = np.full((2,3,200),i+1,dtype="<f8")
                a[1] = 0.
                path = root/kind/"201901.npy"
                np.save(path,a)
                data = {"201901":dict(selected=2,usable=1,file=file_id(path))}
                (root/(kind+".json")).write_text(json.dumps(data))
            def choose(raw,m,extra):
                return pd.DataFrame(dict(added=[extra,extra])),dict(selected=2)
            with patch.object(allset,"MONTHS",("201901",)),patch.object(allset,"selection",choose):
                rows = list(allset.blocks(root,root))
                self.assertEqual([g.added.item() for g,x in rows],[False,True])
                self.assertEqual([x[0,0,0] for g,x in rows],[1.,2.])
                np.save(path,a*3)
                with self.assertRaisesRegex(ValueError,"mismatch"):
                    list(allset.blocks(root,root))


if __name__ == "__main__":
    unittest.main()
