"""Plain arrays for the finite numeric trees, with optional C++ acceleration."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import os
import subprocess
import sys

import numpy as np


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache/station_trees"+(".dylib" if sys.platform=="darwin" else ".so"))


def build():
    LIB.parent.mkdir(exist_ok=True,parents=True)
    tmp=LIB.with_name(f"build-{os.getpid()}-{LIB.name}")
    subprocess.run(["c++","-std=c++17","-O3","-shared","-fPIC","-Wall","-Wextra",
                    str(SOURCE),"-o",str(tmp)],check=True)
    tmp.replace(LIB)


@lru_cache
def native():
    mat=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags="C_CONTIGUOUS")
    ids=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags="C_CONTIGUOUS")
    vec=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags="C_CONTIGUOUS")
    f=ct.CDLL(str(LIB.resolve())).numeric_forest
    f.argtypes=[ct.c_int]*4+[mat,ids,mat,ct.c_double,vec]
    f.restype=ct.c_int
    return f


def pack(model):
    """The value in a leaf already includes learning-rate shrinkage."""
    if model is None:
        return None
    root,table=[],[]
    for stage in model._predictors:
        if len(stage)!=1:
            raise ValueError("Only one-response regression is supported")
        nodes=stage[0].nodes
        if nodes["is_categorical"].any():
            raise ValueError("Categorical splits are unavailable")
        offset=len(table)
        root.append(offset)
        for node in nodes:
            if node["is_leaf"]:
                table.append([-1,float(node["value"]),0,0])
            else:
                table.append([int(node["feature_idx"]),float(node["num_threshold"]),
                              int(node["left"])+offset,int(node["right"])+offset])
    return dict(features=int(model.n_features_in_),base=float(model._baseline_prediction.item()),
                root=root,nodes=table)


class Forest:
    def __init__(self,meta,accelerate=False):
        nodes=np.ascontiguousarray(meta["nodes"],dtype=float)
        root=np.asarray(meta["root"])
        k,base=meta["features"],meta["base"]
        if (not isinstance(k,int) or not 0<k<2**29 or not np.isfinite(base)
            or nodes.ndim!=2 or not 0<len(nodes)<2**29 or nodes.shape[1]!=4
            or not np.isfinite(nodes).all() or root.ndim!=1 or not root.size
            or not np.issubdtype(root.dtype,np.integer) or root[0]!=0
            or (root>=len(nodes)).any() or (root<0).any() or (np.diff(root.astype(int))<=0).any()):
            raise ValueError("Invalid numeric forest")
        f=nodes[:,0]
        branch=f!=-1
        limit=np.repeat(np.r_[root[1:],len(nodes)],np.diff(np.r_[root,len(nodes)]))
        child=nodes[branch,2:]
        if (np.any((f<-1)|(f>=k)|(f!=np.floor(f))) or (child!=np.floor(child)).any()
            or (child<=np.flatnonzero(branch)[:,None]).any() or (child>=limit[branch,None]).any()):
            raise ValueError("Invalid forward tree edges")
        self.table=[(int(v),s,int(left),int(right)) if v!=-1 else (-1,s,0,0)
                    for v,s,left,right in nodes]
        self.nodes,self.root,self.k,self.base=nodes,np.ascontiguousarray(root,dtype=np.int32),k,float(base)
        self.accelerate=accelerate

    def predict(self,x):
        x=np.ascontiguousarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=self.k or not 0<len(x)<2**29 or not np.isfinite(x).all():
            raise ValueError("Unexpected numeric features")
        out=np.empty(len(x))
        if self.accelerate:
            if not LIB.is_file() or LIB.stat().st_mtime<SOURCE.stat().st_mtime:
                raise RuntimeError("Build using python -m experiments.station_trees")
            code=native()(*x.shape,len(self.root),len(self.nodes),x,self.root,self.nodes,self.base,out)
            if code:
                raise ArithmeticError("Invalid tree")
        else:
            for i,row in enumerate(x):
                total=self.base
                for node in self.root:
                    while True:
                        j,s,left,right=self.table[node]
                        if j<0:
                            total+=s
                            break
                        node=left if row[j]<=s else right
                out[i]=total
        if not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite prediction")
        return out


if __name__=="__main__":
    build()
