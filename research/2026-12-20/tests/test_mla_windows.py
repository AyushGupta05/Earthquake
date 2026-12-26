"""Offline USGS selection and native byte-read checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import mla_windows as win


def row(num, **changes):
    fields = dict.fromkeys(win.FIELDS, "")
    fields.update(source_id="ev"+str(num), station_network_code="XX", station_code="ABC",
                  trace_channel="BH", trace_name="bucket1$%d,:3,:4800"%num,
                  source_magnitude_type="mb", source_origin_time="2019-01-02T00:00:00",
                  trace_start_time="2019-01-01T23:59:10.000Z", source_magnitude=5.9,
                  source_depth_km=21.,source_latitude_deg=-31.,source_longitude_deg=105.,
                  station_elevation_m=100.,station_latitude_deg=-32.,station_longitude_deg=104.,
                  trace_sampling_rate_hz=40., path_ep_distance_km=100.,
                  trace_Pn_arrival_sample=2400,trace_Pn_status="manual")
    fields.update(changes)
    return fields


class TestSelection(unittest.TestCase):
    def test_eligibility(self):
        frame = pd.DataFrame([
            row(0,trace_Pg_status="automatic",trace_Pg_arrival_sample=2300),
            row(1,trace_P_status="manual",trace_P_arrival_sample=2400),
            row(2,source_latitude_deg=30.,source_longitude_deg=-110.),
            row(3,source_depth_km=-.01),
            row(4,source_latitude_deg=40.,source_longitude_deg=21.),
            row(5,source_latitude_deg=20.,source_longitude_deg=130.),
            row(6,trace_Pn_arrival_sample=4601),
            row(7,trace_Pn_arrival_sample=1000),
            row(8,station_latitude_deg=-110.),
            row(9,trace_Pn_status=""),row(10,path_ep_distance_km=1001.),
            row(11,station_network_code=" "),
            row(12,trace_Pn_arrival_sample=2400.5),
            row(13,trace_sampling_rate_hz=20.),row(14,source_magnitude=np.nan),
            row(15,trace_channel="EH"),row(16,path_ep_distance_km=1000.),
        ])
        x,stats = win.identify(frame,"201901")
        self.assertEqual(stats["early"],1)
        self.assertEqual(dict(zip(x.source_id,x.phase)),dict(ev0="Pg",ev1="P",ev16="Pn"))
        self.assertEqual(x[x.source_id=="ev0"].pick.item(),2300)
        with self.assertRaisesRegex(ValueError,"month"):
            win.identify(frame,"201902")

    def test_stable_dedup_and_limit(self):
        with TemporaryDirectory() as tmp:
            path = win.path_of(Path(tmp),"201901")
            path.parent.mkdir()
            frame = pd.DataFrame([row(0),row(1),row(2,source_id="ev1"),
                                  row(3,source_id="ev1",station_network_code="ZZ")])
            x,stats = win.identify(frame,"201901")
            self.assertEqual(stats["duplicates"],1)
            self.assertEqual(len(x),3)
            y,_ = win.identify(frame.iloc[::-1],"201901")
            self.assertEqual(x.trace_name.tolist(),y.trace_name.tolist())
            frame.to_csv(path,index=False)
            with patch.object(win,"LIMIT",2):
                a,_ = win.selection(Path(tmp),"201901")
                b,_ = win.selection(Path(tmp),"201901",True)
            self.assertEqual(len(a),2)
            self.assertEqual(a.trace_name.tolist()+b.trace_name.tolist(),x.trace_name.tolist())
            with self.assertRaises(ValueError):
                win.identify(pd.concat([frame,frame],ignore_index=True),"201901")


class TestPhysicalRead(unittest.TestCase):
    def test_span(self):
        info = {"bucket1":(128,(2,3,512),"<f8"),"bucket2":(0,(3,200),"<f4")}
        expected = 128+(3*512+200)*8
        self.assertEqual(win.spans("bucket1$1,:3,:400",200,info)[1],
                         (expected+512*8,expected+712*8))
        self.assertEqual(win.spans("bucket2",0,info)[2],(1600,2400))
        for name in ("bucket1$0,:3,:399","bucket1$2,:3,:400","bucket1$1,:3,:513",
                     "bucket1","bucket1$1,:2,:512","bucket2$0,:3,:200","bucket2"):
            with self.assertRaises(ValueError):
                win.spans(name,200,info)

    def test_offline_round_trip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = win.path_of(root,"201901")
            path.parent.mkdir()
            frame = pd.DataFrame([row(0),row(1),row(2,trace_name="bucket2")])
            frame.to_csv(path,index=False)
            raw = np.arange(2*3*5000,dtype="<f8").reshape(2,3,-1)
            other = np.arange(3*4800,dtype="<f4").reshape(3,-1)+500
            blob = raw.tobytes()+other.tobytes()
            info = {"bucket1":(0,raw.shape,"<f8"),"bucket2":(raw.nbytes,other.shape,"<f4")}
            def fake(url,spans):
                return {(i,j):blob[i:j] for i,j in spans}
            with patch.object(win,"layout",return_value=info),patch.object(win,"fetch",fake):
                key = win.acquire(root,"201901")
            self.assertEqual(win.acquire(root,"201901",key,offline=True),key)
            self.assertEqual(key["usable"],3)
            x,_ = win.selection(root,"201901")
            dest = root/"windows"/"201901.npy"
            result = np.load(dest)
            for wave,name in zip(result,x.source_id,strict=True):
                src = other if name=="ev2" else raw[int(name[-1])]
                np.testing.assert_array_equal(wave,src[:,2400:2600])
            with self.assertRaises(ValueError):
                win.acquire(root,"201901",dict(key,file="x"),offline=True)
            result[0] = 0.
            result[1,0,0] = np.nan
            np.testing.assert_array_equal(win.valid(result),[False,False,True])
            np.save(dest,result)
            with self.assertRaises(ValueError):
                win.acquire(root,"201901",key,offline=True)


if __name__ == "__main__":
    unittest.main()
