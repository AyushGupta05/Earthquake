import tempfile
import unittest
from pathlib import Path
from hashlib import sha256

import pandas as pd

from experiments.station_recheck import check_bundle,filename


class TestCheck(unittest.TestCase):
    def test_inconsistent_bootstrap(self):
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            items = []
            for k in range(5):
                path = filename(folder,"chile",k)
                data = str(k).encode()
                path.write_bytes(data)
                items.append(dict(fold=k,file=path.name,sha256=sha256(data).hexdigest(),size=len(data)))
            pd.DataFrame(items).to_csv(folder/"decisions_chile_manifest.csv",index=False)
            out = check_bundle(folder,"chile",3)
            self.assertEqual(out.read_bytes(),b"3")
            out.write_bytes(b"4")
            with self.assertRaises(ValueError):
                check_bundle(folder,"chile",3)
