"""Check large row writes and random gathers across 32-bit byte offsets before training."""
import argparse
import numpy as np
import torch


def probe(n,width,device):
    cells=3*width
    row=np.arange(n,dtype=np.int32)
    stride=4096
    rng=np.random.default_rng(123)
    far=np.arange(0,n,512)
    select=np.unique(np.r_[0,n-1,far,far[1:]-1,rng.integers(0,n,8192),
                          np.arange(2**32//(4*cells)-101,2**32//(4*cells)+101)])
    select=select[(select>=0)&(select<n)]
    rng.shuffle(select)
    def draw(ix):
        # All integers are exactly representable in binary32 and carry a row signature.
        return (row[ix,None,None]+np.arange(cells,dtype=np.int32).reshape(1,3,width)*6553).astype("f4")
    tensor=torch.empty((n,3,width),device=device)
    for first in range(0,n,stride):
        active=slice(first,min(n,first+stride))
        tensor[active]=torch.tensor(draw(active),device=device)
        if device=="mps" and first%(8*stride)==0:
            torch.mps.synchronize()
    for i in range(0,len(select),1024):
        ids=select[i:i+1024]
        result=tensor[torch.as_tensor(ids,device=device)].cpu().numpy()
        np.testing.assert_array_equal(result,draw(ids))
    print(width,n,tensor.numel()*tensor.element_size(),"bytes,",len(select),"random/boundary rows passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--n",type=int,default=1189768)
    a=p.parse_args()
    for size in (300,500):
        probe(a.n,size,a.device)
