"""Training-only negative-control data. Five pre-arrival seconds ending one second before P."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments.prepare_geofon import windows,retrieve
from experiments.prefix_check import resample_prefix


def main(args):
    sys.path.insert(0,str(args.study.resolve()))
    import geofon_prep as geo
    folder = args.root/"geofon"
    frame = geo.select(pd.read_csv(folder/"metadata.csv",low_memory=False),2000)
    starts = np.array([u for u,_ in windows(json.loads((folder/"index.json").read_text()),frame)])
    rates = frame.trace_sampling_rate_hz.to_numpy(float)
    h = rates.astype(int)
    if ((h!=rates).any() or (frame.trace_P_arrival_sample.round().to_numpy(int)<6*h).any()):
        raise ValueError("Need a complete native-rate pre-arrival window")
    spans = [(int(s-6*k*8),int(s+k*8)) for s,k in zip(starts,np.repeat(h,3))]
    # Include an overlap for alignment only. It is discarded after comparison.
    data = retrieve(spans,folder/"before",args.workers)
    original = np.load(folder/"native.npy",mmap_mode="r")
    background = np.zeros_like(original,subok=False)
    for i,(rate,row) in enumerate(zip(h,frame.itertuples())):
        v = np.stack([data[spans[3*i+j]] for j in (2,1,0)])/row.station_sensitivity_counts_spm
        if not np.array_equal(v[:,6*rate:].astype("f4"),original[i,:,:rate]):
            raise ArithmeticError("Alignment differs from native crop")
        background[i,:,:5*rate] = v[:,:5*rate]
    out = np.empty((len(h),3,500),"f4")
    for i in range(0,len(h),2048):
        s = slice(i,i+2048)
        out[s] = resample_prefix(background[s],rates[s],5)
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite background")
    x = out-out.mean(-1,keepdims=True)
    rms = np.sqrt(np.mean(x.astype(float)**2,axis=(1,2)))
    np.save(folder/"background.npy",out)
    np.save(folder/"background_loga.npy",np.log10(rms.clip(min=1.e-15)))
    print("All first seconds match",len(h),"floor count",sum(rms<1.e-15),
          "pre-P RMS",np.quantile(rms,[0.,.05,.5,.95,1.]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--workers",type=int,choices=(1,2),default=1)
    main(p.parse_args())
