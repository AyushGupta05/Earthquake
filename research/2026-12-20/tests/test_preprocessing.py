from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from experiments.prepare_cwa import align_years
from experiments.replay import physical_prefix
from experiments.replay_identity import ensure,signature
from experiments.pin_windows import digest,verify
from experiments.local_fit import ensure_config
from experiments.prefix_check import completed
from experiments.training_panel import stratify


class TestPreparation(unittest.TestCase):
    def test_sampling_all_nonempty_strata(self):
        rows = np.arange(5)
        y = np.array([3.,3.,4.,5.,5.])
        with self.assertRaises(ValueError):
            stratify(rows,y,5.,3,14)
        ix,w = stratify(rows,y,5.,4,14)
        self.assertEqual(set(y[ix]),set(y))
        self.assertEqual(w.sum(),len(y))

    def test_prefix_distance_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            check = Path(tmp)/"main.npz"
            aux = Path(tmp)/"distance.npy"
            check.write_bytes(b"main")
            with self.assertRaises(ValueError):
                completed("a",check,aux)
            aux.write_bytes(b"distance")
            sig = completed("a",check,aux)
            aux.write_bytes(b"other")
            self.assertNotEqual(sig,completed("a",check,aux))

    def test_missing_model_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"mix").mkdir()
            (root/"mix/f0_s0.npz").touch()
            with self.assertRaises(ValueError):
                ensure_config(root,{"batch":2})
            ensure_config(root/"new",{"batch":2})
            ensure_config(root/"new",{"batch":2})
            with self.assertRaises(ValueError):
                ensure_config(root/"new",{"batch":4})

    def test_resume_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ["common.py","models.py","meta.npz","scale.npy","wave16.npy"]:
                (root/name).write_bytes(name.encode())
            for suffix in ("","_s2","_s3"):
                where=root/"cat"/("mix_nll"+suffix)
                where.mkdir(parents=True)
                for name in ["record.json"]+[f"fold{i}_model.pt" for i in range(5)]:
                    (where/name).write_bytes(name.encode())
            def make():
                return signature(root,root,root,"cat",["mix"],"cpu",512,"pricing",10)
            origin=make()
            folder=root/"pricing"
            targets=[folder/"panel0.npz"]
            ensure(folder,origin,targets)
            targets[0].touch()
            ensure(folder,make(),targets)
            (where/"fold4_model.pt").write_bytes(b"modified weights")
            with self.assertRaises(ValueError):
                ensure(folder,make(),targets)
            with self.assertRaises(ValueError):
                ensure(root/"unsigned",origin,targets)

    def test_partial_replacement(self):
        x=np.ones((20,3,500),dtype="<f4")
        pinned=dict(content=digest(x))
        verify(x,pinned)
        x[-1,1,39]=2.
        with self.assertRaises(ValueError):
            verify(x,pinned)

    def test_channels_in_physical_units(self):
        x = torch.arange(600,dtype=torch.float32).reshape(1,3,200)
        factor = torch.tensor([[2.,3.,5.]])
        v = physical_prefix(x,factor,1,"h90")
        c = torch.arange(100)-49.5
        self.assertTrue(torch.equal(v[0],torch.stack([-3*c,2*c,5*c])))
        x[:,:,100:] = 456.
        self.assertTrue(torch.equal(v,physical_prefix(x,factor,1,"h90")))

    def test_cwa_years(self):
        x = pd.DataFrame(dict(year=[2014,2013,2014,2013],
                              trace_p_arrival_sample=[12.,10.,14.,11.]))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for year,picks in [(2013,[10,11]),(2014,[12,14])]:
                (folder/str(year)).mkdir()
                np.savez(folder/str(year)/"index.npz",valid=[True,False],pick=picks)
            z,m = align_years(x,folder)
            self.assertEqual(list(m),[2013,2014])
            self.assertEqual(z.trace_p_arrival_sample.tolist(),[10.,11.,12.,14.])
            with self.assertRaises(ValueError):
                align_years(x.iloc[::-1],folder)
