"""Read the event-level attributes of the public CEED archives, independently of station CSV fields."""
import argparse
from hashlib import sha256
from pathlib import Path
import struct
import json

import numpy as np
import pandas as pd

from experiments.prepare_ceed import BASE, descendants, heaps, string_at, YEARS
from experiments.prepare_cwa import records


PINS = Path(__file__).resolve().parents[1]/"results/ceed_origins.json"
COLUMNS = ("latitude","longitude","magnitude","depth_km")
KEYS = [f"nc{y}" for y in YEARS]+[r+str(y) for y in range(2014,2019) for r in ("nc","sc")]


def fields(block):
    pos = 0
    while pos+8<=len(block):
        tag,n,flag = struct.unpack_from("<HHB",block,pos)
        if n%8 or pos+8+n>len(block):
            raise ValueError("Invalid v1 group message")
        data = block[pos+8:pos+8+n]
        pos += 8+n
        if tag==16:
            yield "extension",struct.unpack("<QQ",data)
        elif tag==12:
            ver,_,a,b,c = struct.unpack_from("<BBHHH",data)
            if ver!=1 or flag&2 or a<1 or data[7+a]:
                raise ValueError("Expected unshared named v1 attributes")
            name = data[8:7+a].decode("ascii")
            if name not in COLUMNS:
                continue
            off = 8+((a+7)//8)*8
            typ = data[off:off+b]
            off += ((b+7)//8)*8
            sp = data[off:off+c]
            off += ((c+7)//8)*8
            if (len(typ)!=20 or typ[0]!=17 or typ[1]&1 or
                    struct.unpack_from("<I",typ,4)[0]!=8 or sp[:2]!=b"\x01\x00"
                    or len(data)!=off+8):
                raise ValueError("Expected scalar float64 attribute "+name)
            yield name,struct.unpack_from("<d",data,off)[0]
    if pos!=len(block):
        raise ValueError("Incorrect alignment")


def locate(url,folder):
    root = heaps(url,{680:""},1,folder/"root")[""]
    obj = {}
    for _,off,a,kind,_,_ in descendants(url,{136:""},1,folder/"root"):
        event = string_at(root,off)
        if kind==1:
            if a in obj:
                raise ValueError("Duplicate event object")
            obj[a] = event
    if not obj or len(obj)!=len(set(obj.values())):
        raise ValueError("Missing or duplicate event name")
    return obj


def initial_messages(url,obj,folder):
    # A small number of groups have a larger initial allocation (e.g.
    # ci37359784 in sc2015). Messages may span byte 40 in such groups.
    longer = {}
    for pos,b in records(url,obj,40,1,folder/"prefix"):
        n, = struct.unpack_from("<I",b,8)
        if b[:2]!=b"\x01\x00" or not 24<=n<=65536 or n%8:
            raise ValueError("Expected a bounded v1 group header")
        if n==24:
            yield obj[pos],b[16:]
        else:
            longer.setdefault(n,{})[pos+40] = obj[pos],b[16:]
    for n,group in sorted(longer.items()):
        for start,tail in records(url,group,n-24,1,folder/f"initial_{n}"):
            name,head = group[start]
            yield name,head+tail


def retrieve(url,obj,folder):
    print("Reading",url,len(obj),"events",flush=True)
    meta = {name:{} for name in obj.values()}
    blocks = {}
    def accept(name,buf,queue):
        for field,value in fields(buf):
            if field=="extension":
                link,n = value
                if link in queue or n<8 or n>65536 or n%8:
                    raise ValueError("Invalid group extension")
                queue[link] = name,n
            else:
                if field in meta[name]:
                    raise ValueError("Duplicate coordinate")
                meta[name][field] = value
    for name,buf in initial_messages(url,obj,folder):
        accept(name,buf,blocks)
    for level in range(10):
        if not blocks:
            break
        batch,blocks = blocks,{}
        # A bounded set of metadata block sizes is used by this HDF5 release.
        batch = {k:(name,n) for k,(name,n) in batch.items() if len(meta[name])<len(COLUMNS)}
        sizes = sorted({n for name,n in batch.values()})
        print("Extensions",level,len(batch),sizes[:15],flush=True)
        for size in sizes:
            offsets = [k for k,(_,n) in batch.items() if n==size]
            for start,data in records(url,offsets,size,1,folder/f"extension{level}_{size}"):
                accept(batch[start][0],data,blocks)
    info = meta.pop("data_format",{})
    if info:
        raise ValueError("Unexpected fields in the format header")
    frame = pd.DataFrame.from_dict(meta,orient="index",columns=COLUMNS)
    if len(frame)!=len(meta) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Missing event attributes")
    if not (frame.latitude.between(-90,90)&frame.longitude.between(-180,180)).all():
        raise ValueError("Bad geographic coordinates")
    return frame.rename_axis("source_id").reset_index()


def read(root,key,check=True):
    path = root/"place"/key/"events.csv"
    if check:
        pin = json.loads(PINS.read_text())[key]
        if sha256(path.read_bytes()).hexdigest()!=pin:
            raise ValueError("Unexpected event origin data")
    return pd.read_csv(path,float_precision="round_trip").set_index("source_id")


def acquire(root,key):
    folder = root/"place"/key
    folder.mkdir(parents=True,exist_ok=True)
    url = BASE+f"waveforms{key}.hdf5"
    path = folder/"events.csv"
    if not path.exists():
        # Reuse existing symbol tables if already complete for that file.
        old = root/"ceed"/key[2:] if int(key[2:])>=2019 else root/"transfer_ceed"/key
        obj = locate(url,old if (old/"lookup.npz").exists() else folder)
        result = retrieve(url,obj,folder)
        tmp = path.with_suffix(".tmp")
        result.sort_values("source_id").to_csv(tmp,index=False)
        tmp.replace(path)
    data = read(root,key,PINS.exists())
    digest = sha256(path.read_bytes()).hexdigest()
    print(key,len(data),digest,flush=True)
    return digest


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys",nargs="*")
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--pin",action="store_true")
    a = p.parse_args()
    if any(key not in KEYS for key in a.keys) or (a.pin and (a.keys or PINS.exists())):
        raise ValueError("Use known keys and pin only the complete catalogue once")
    out = {key:acquire(a.root,key) for key in (a.keys or KEYS)}
    if a.pin:
        with PINS.open("x") as f:
            json.dump(out,f,indent=2)
            f.write("\n")
