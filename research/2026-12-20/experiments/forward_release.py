"""P59. Download the official public test period one shard at a time, verifying each file."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import time
from urllib.error import HTTPError,URLError
from urllib.request import Request,urlopen
from http.client import HTTPException

REVISION = "3676395a1aea2ba454c44af00e11704cdc557564"
BASE = "https://huggingface.co/datasets/AI4EPS/CEED/resolve/"+REVISION+"/"
PINS = Path(__file__).resolve().parents[1]/"results"/"forward_release.json"
KEYS = [f"{s}edc/{y}" for s in ("nc","sc") for y in (2024,2025)]
BLOCK = 2**20


def read():
    table = json.loads(PINS.read_text())
    if table["revision"]!=REVISION or table["repo"]!="AI4EPS/CEED":
        raise ValueError("Repository changed")
    files = table["files"]
    counts = [7,8,10,7]
    wanted = {k+"/"+f for k,n in zip(KEYS,counts)
              for f in ["manifest.json","index.parquet",*(f"{i:04d}.parquet" for i in range(n))]}
    if (set(files)!=wanted or not all(re.fullmatch("[0-9a-f]{64}",v["sha256"])
            and 0<v["bytes"]<=1024*BLOCK for v in files.values())):
        raise ValueError("Incomplete release pins")
    return files


def verify(path,item):
    if path.stat().st_size!=item["bytes"]:
        raise ValueError(f"Invalid file size for {path}")
    h = sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(4*BLOCK),b""):
            h.update(data)
    if h.hexdigest()!=item["sha256"]:
        raise ValueError(f"Wrong file hash for {path}")
    return path


def transfer(name,dst,size):
    n = dst.stat().st_size if dst.exists() else 0
    if n==size:
        return
    if not 0<=n<size:
        raise ValueError("Unexpected partial file")
    if shutil.disk_usage(dst.parent).free<size-n+10*2**30:
        raise OSError("Insufficient disk space for CEED shard")
    headers = {"Accept-Encoding":"identity","User-Agent":"academic-event-study/1.0"}
    if n:
        headers["Range"] = "bytes="+str(n)+"-"
    req = Request(BASE+name,headers=headers)
    with urlopen(req,timeout=120) as reply:
        if reply.status==200:
            n = 0
        elif reply.status!=206 or reply.getheader("Content-Range")!=f"bytes {n}-{size-1}/{size}":
            raise ValueError("Unexpected partial response")
        with dst.open("ab" if n else "wb") as out:
            while n<size:
                data = reply.read(min(BLOCK,size-n))
                if not data:
                    raise EOFError("Short read")
                out.write(data)
                n += len(data)
            if reply.read(1):
                raise ValueError("Long response")


def acquire(root,name,item,offline=False):
    path = root/name
    if offline or path.is_file():
        return verify(path,item)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+".part")
    for attempt in range(7):
        try:
            transfer(name,tmp,item["bytes"])
            verify(tmp,item)
            tmp.replace(path)
            return path
        except (EOFError,URLError,HTTPException,ConnectionError,TimeoutError) as e:
            code = getattr(e,"code",None)
            if attempt==6 or (isinstance(e,HTTPError) and code in (401,403,404)):
                raise RuntimeError(f"Could not acquire {name}, {type(e).__name__} {code}") from None
            print("Retrying",name,type(e).__name__,code,flush=True)
            time.sleep(min(2**(attempt+1),60))
    raise RuntimeError("Download loop did not finish")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/next"))
    p.add_argument("--offline",action="store_true")
    p.add_argument("--keys",nargs="+",default=KEYS,choices=KEYS)
    p.add_argument("--metadata-only",action="store_true")
    args = p.parse_args()
    for key,item in read().items():
        if key.rsplit("/",1)[0] not in args.keys:
            continue
        if args.metadata_only and Path(key).name not in ("index.parquet","manifest.json"):
            continue
        print("Checking",key,item["bytes"],flush=True)
        start = time.monotonic()
        acquire(args.root,key,item,args.offline)
        print("Verified",key,round(time.monotonic()-start,2),flush=True)
