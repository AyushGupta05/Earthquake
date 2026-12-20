"""Bounded reads of selected windows from public, contiguous SeisBench HDF5 arrays."""
import io
import re
import threading
from functools import lru_cache
from time import sleep

import requests
from urllib3.exceptions import HTTPError

MIRROR = "https://seisbench.gfz-potsdam.de/mirror/datasets/"
LOCAL = threading.local()


def session():
    if not hasattr(LOCAL, "client"):
        LOCAL.client = requests.Session()
        LOCAL.client.headers.update({"Accept-Encoding": "identity"})
    return LOCAL.client


def fetch(url, spans):
    """Return a map of (start, exclusive end) to bytes. Validate each HTTP range."""
    spans = sorted(set(spans))
    if not spans or any(a < 0 or b <= a for a, b in spans):
        raise ValueError("invalid ranges")
    # Overlapping P windows or adjacent HDF5 metadata blocks may be joined by
    # the server. Combine them ourselves and then restore the requested spans.
    merged, owner = [], []
    for a, b in spans:
        if merged and merged[-1][1] >= a:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
        owner.append(len(merged)-1)
    if len(merged) != len(spans):
        data = fetch(url, merged)
        return {(a, b): data[merged[i]][a-merged[i][0]:b-merged[i][0]] for i, (a, b) in zip(owner, spans)}
    limit = sum(b - a + 512 for a, b in spans) + 4096
    ranges = ",".join(f"{a}-{b - 1}" for a, b in spans)
    for attempt in range(4):
        try:
            with session().get(url, headers={"Range": "bytes=" + ranges},
                               stream=True, timeout=(10, 60)) as r:
                r.raise_for_status()
                if r.status_code != 206:
                    raise ValueError(f"Mirror ignored {len(spans)} ranges")
                data = r.raw.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("Response too large")
                if len(spans) == 1:
                    hdr = r.headers["Content-Range"].split("/")[0]
                    a, b = spans[0]
                    if len(data) != b - a or hdr.lower() != f"bytes {a}-{b-1}":
                        raise ValueError(f"Range mismatch: {hdr}")
                    return {(a, b): data}
                result = {}
                for m in re.finditer(rb"(?i)content-range: bytes (\d+)-(\d+)/\d+\r\n\r\n", data):
                    a, b = int(m[1]), int(m[2]) + 1
                    if data[m.end()+b-a:m.end()+b-a+2] != b"\r\n":
                        raise ValueError("Malformed part length")
                    result[(a, b)] = data[m.end():m.end()+b-a]
                if sorted(result) != spans:
                    raise ValueError(f"Missing part, expected {len(spans)} got {len(result)}")
                return result
        except (requests.RequestException, HTTPError, OSError, KeyError, ValueError):
            if attempt == 3:
                raise
            sleep(2**attempt)


class HeaderReader(io.RawIOBase):
    """File object strictly for HDF5 headers. Waveforms are retrieved independently."""
    def __init__(self, url, block=16384):
        self.url = url
        r = session().head(url, timeout=30)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.block = block

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    @lru_cache(maxsize=2048)
    def _block(self, start):
        end = min(start + self.block, self.size)
        return fetch(self.url, [(start, end)])[start, end]

    def readinto(self, buf):
        n = 0
        while n < len(buf) and self.pos < self.size:
            base = self.pos // self.block * self.block
            chunk = self._block(base)[self.pos-base:self.pos-base+len(buf)-n]
            buf[n:n+len(chunk)] = chunk
            n += len(chunk)
            self.pos += len(chunk)
        return n


def scan(url, buckets):
    import h5py
    offsets = {}
    with h5py.File(HeaderReader(url), "r") as h:
        print("source order", h["data_format"].attrs.get("component_order"))
        for i, name in enumerate(buckets):
            ds = h["data"][name]
            if ds.id.get_offset() is None or ds.chunks is not None or ds.dtype.kind not in ("f","i"):
                raise ValueError(f"{name} is not a contiguous numeric dataset")
            offsets[name] = [ds.id.get_offset(), ds.shape, ds.dtype.str]
            if i % 30 == 0:
                print(i, name, offsets[name], flush=True)
    return offsets
