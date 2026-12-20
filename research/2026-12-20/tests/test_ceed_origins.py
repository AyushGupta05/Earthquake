import struct
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.ceed_origins import fields, initial_messages
from experiments.verify_ceed import distance, stats


class EventLocations(unittest.TestCase):
    def test_nonstandard_header(self):
        raw = struct.pack("<HHIQQ",16,16,0,321,56)+bytes(56)
        def get(url,keys,size,workers,path):
            if size==40:
                return [(55,struct.pack("<B7xI4x",1,len(raw))+raw[:24])]
            self.assertEqual(list(keys),[95])
            self.assertEqual(size,56)
            return [(95,raw[24:])]
        with patch("experiments.ceed_origins.records",get):
            self.assertEqual(list(initial_messages("test",{55:"event"},Path())),[("event",raw)])

    def test_extension_and_attributes(self):
        def attr(s,val):
            key = s.encode("ascii")+b"\0"
            typ = bytes.fromhex("11203f000800000000004000340b0034ff030000")
            padded = key+b"\0"*((-len(key))%8)
            a = struct.pack("<BBHHH",1,0,len(key),len(typ),8)+padded+typ+bytes(4)+bytes([1])+bytes(7)+struct.pack("<d",val)
            return struct.pack("<HHI",12,len(a),0)+a
        data = struct.pack("<HHIQQ",16,16,0,321,56)+attr("latitude",40.2735)+attr("longitude",-124.300333)
        self.assertEqual(list(fields(data)),[("extension",(321,56)),("latitude",40.2735),("longitude",-124.300333)])
        with self.assertRaises(ValueError):
            list(fields(data[:-1]))
        with self.assertRaises(ValueError):
            list(fields(data+b"\0"))

    def test_group_contamination_uses_low_events(self):
        before = pd.DataFrame(dict(records=[10,4,30],cluster=[0,1,2],fold=[1,2,2],
                mag=[5.6,1.,5.4],lat=[8.,8.,8.],lon=[1.,2.,3.]))
        after = before.assign(cluster=[0,0,1],fold=[1,1,2])
        row = stats(before,after).iloc[-1]
        self.assertEqual(row.split_sequences,1)
        self.assertEqual(row.affected_records,10)
        self.assertEqual(row.reassigned,0)
        self.assertEqual(row.max_offset_km,0.)

    def test_coastal_reference(self):
        d = distance(*[np.array([x]) for x in [40.11223,-123.8965,40.2735,-124.300333]])
        self.assertLess(abs(d[0]-38.770757),.15)
