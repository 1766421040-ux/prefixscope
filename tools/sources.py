"""Fetch/normalize published JSONL, or recheck the frozen offline tapes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prefixscope import Tape, read_trace

MANIFEST = json.loads((ROOT / "experiments/sources.json").read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def check(p, record):
    if p.stat().st_size != record["bytes"] or sha(p) != record["sha256"]:
        raise ValueError(f"source size or digest mismatch: {p}")


def obtain(base, record, download=False):
    path = base / record["source"] / record["filename"]
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            temp = Path(tmp) / "incoming"
            with urlopen(record["url"], timeout=180) as read, temp.open("wb") as write:
                shutil.copyfileobj(read, write)
            check(temp, record)
            if path.exists():
                raise FileExistsError(path)
            os.replace(temp, path)
    check(path, record)
    return path


def name_for(key, order):
    return key + ("" if order == "arrival" else "-reverse") + ".pst.gz"


def convert(path, dest, block, order):
    tape = read_trace(path, block, order=order)
    if dest.exists():
        if Tape.load(dest) != tape:
            raise ValueError(f"existing tape differs: {dest}")
    else:
        tape.export(dest)
    print(dest.name, len(tape.rows), tape.tokens, sha(dest), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--download", action="store_true", help="download missing public files only")
    p.add_argument("--only", choices=list(MANIFEST), nargs="+")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for key in args.only or MANIFEST:
        meta = MANIFEST[key]
        src = obtain(args.raw_dir, meta, args.download)
        orders = ["arrival", "reverse-ties"] if meta["source"] == "mooncake" else ["arrival"]
        for order in orders:
            convert(src, args.out / name_for(key, order), meta["block"], order)


if __name__ == "__main__":
    main()
