"""Exact input signatures for the two expensive archived-model replay stages."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch


def file_id(path):
    h = sha256()
    with path.open("rb") as src:
        for block in iter(lambda:src.read(8<<20),b""):
            h.update(block)
    return h.hexdigest()


def signature(study,weights,folder,cat,heads,device,batch,stage,n=None):
    inputs = {name:file_id(folder/name) for name in ("meta.npz","wave16.npy","scale.npy")}
    implementation = {name:file_id(study/name) for name in ("common.py","models.py")}
    source = ["replay.py","bin_repair.py"]
    if stage=="pricing":
        source.append("training_panel.py")
    implementation.update({name:file_id(Path(__file__).with_name(name)) for name in source})
    files = {}
    for head in heads:
        for suffix in ("","_s2","_s3"):
            stub = head+"_nll"+suffix
            for name in ["record.json"]+[f"fold{i}_model.pt" for i in range(5)]:
                files[f"{stub}/{name}"] = file_id(weights/cat/stub/name)
    item = dict(inputs=inputs,source=implementation,models=files,cat=cat,heads=list(heads),
        device=str(device),batch=batch,stage=stage,n=n,numpy=np.__version__,torch=str(torch.__version__),
        maxlogr=os.getenv("TAILWORK_MAXLOGR","3.0"),maxmag=os.getenv("TAILWORK_MAXMAG","7.5"))
    return sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()


def ensure(folder,key,targets):
    """Never attach provenance to orphaned outputs from a previous run."""
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/"inputs.sha256"
    if path.exists():
        if path.read_text().strip()!=key:
            raise ValueError(f"Inputs changed for {folder}. Use a fresh cache for a new replay.")
    elif any(p.exists() for p in targets):
        raise ValueError(f"Unsigned existing outputs in {folder}. Use a fresh cache for a new replay.")
    else:
        with path.open("x") as stream:
            stream.write(key+"\n")
