"""Replay two legal completions of exactly the same coarse trace.

Only this file needs to open the original data to project observations. Replays
take a coarse Tape, with within-block labels removed. The reference backend
uses the pinned upstream core instead of the independent ordered dictionaries.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from prefixscope import Tape
from prefixscope.physical import identities, replay as native

NAMES = ("thinking", "traceA", "traceB", "coder", "conversation", "toolagent",
         "conversation-reverse", "toolagent-reverse")
SLOTS = (8192, 16384)
PAGE, BLOCK = 16, 512
SELECT = (0, 31)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def plan():
    digest = sha((HERE / "protocol.md").read_bytes())
    if digest != (HERE / "protocol.sha256").read_text("ascii").split()[0]:
        raise ValueError("protocol changed")
    return digest


def encode(val):
    return (json.dumps(val, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def observe_file(name):
    if name not in NAMES:
        raise ValueError("unknown file")
    obs = Tape.load(ROOT / "data" / (name + ".pst.gz")).coarsen(BLOCK)
    if any(not 0 < r.tokens <= PAGE * min(SLOTS) for r in obs.rows):
        raise ValueError("one request cannot fit")
    return obs


def completion(obs, share, page=PAGE):
    # Check the entire observable stream again, including order and lengths.
    candidate = obs.resolve(page, share)
    if candidate.coarsen(obs.block).canonical_bytes() != obs.canonical_bytes():
        raise ValueError("completion does not reproject")
    return candidate


def counts(candidate, capacity, reference):
    if reference:
        from compat.vllm092 import replay
        return replay(identities(candidate), capacity, page=candidate.block)
    return list(native(candidate, candidate.block, capacity))


def collect(obs, reference, progress=None):
    if obs.block != BLOCK:
        raise ValueError("input to collector must already be masked")
    result = {"plan": plan(), "observation": sha(obs.canonical_bytes()), "streams": {}}
    for share in SELECT:
        fine = completion(obs, share)
        row = result["streams"][str(share)] = {"path": sha(fine.canonical_bytes())}
        for capacity in SLOTS:
            values = counts(fine, capacity, reference)
            if len(values) != len(obs.rows):
                raise ValueError("missing request")
            row[str(capacity)] = values
            if progress:
                progress(share, capacity, len(values), sum(values))
    return result


def load(folder, name):
    if name not in NAMES:
        raise ValueError("unknown file")
    return json.loads(gzip.decompress((folder / (name + ".json.gz")).read_bytes()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=NAMES, nargs="+", default=NAMES)
    p.add_argument("--reference", action="store_true", help="run the vLLM 0.9.2 CPU metadata path")
    p.add_argument("--record", type=Path, help="save fresh reference arrays in a NEW directory")
    a = p.parse_args()
    if a.record:
        if not a.reference:
            p.error("--record requires --reference")
        a.record.mkdir(parents=True, exist_ok=False)
    for name in a.only:
        def progress(share, cap, n, hits):
            print(name, "share", share, cap, "slots", n, "requests", hits, "hit pages", flush=True)
        result = collect(observe_file(name), a.reference, progress)
        if a.record:
            path = a.record / (name + ".json.gz")
            with path.open("xb") as f:
                f.write(gzip.compress(encode(result), compresslevel=6, mtime=0))
        elif encode(load(HERE / "counts", name)) != encode(result):
            raise ValueError("physical counts differ for " + name)
    print("Recorded" if a.record else "Verified", len(a.only), "traces with",
          "vLLM 0.9.2 (metadata)" if a.reference else "the independent queue")


if __name__ == "__main__":
    main()
