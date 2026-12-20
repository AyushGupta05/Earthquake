"""Verify the locally recorded development protocols and any documented changes."""
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root=Path(".")):
    corrections = json.loads((root/"results/audit/corrections.json").read_text())
    n, changed = 0, set()
    for listing in sorted((root/"results").glob("freeze*.sha256")):
        for line in listing.read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            path = root/name
            if digest(path) != expected:
                record = corrections.get(name, {})
                saved = root/"results/audit/initial"/(name+".orig")
                if (not saved.is_file() or digest(saved) != expected or
                        digest(path) != record.get("updated") or not record.get("explanation")):
                    raise ValueError(f"Unaccounted change to {name}")
                print(f"{listing.name} verified earlier and current {name}. {record['explanation']}")
                changed.add(name)
            n += 1
    if set(corrections)!=changed or not n:
        raise ValueError("Missing snapshot or stale correction entry")
    print(f"Verified {n} entries, including {len(changed)} documented changes")


if __name__ == "__main__":
    check()
