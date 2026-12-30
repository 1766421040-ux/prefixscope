"""Exploratory counterexample generation for cache expansion.

Construct ONE completion, then use exactly that completion for both pools.
The request-length clock is a heuristic; the conclusion uses actual hits.
"""
from __future__ import annotations
import argparse
from collections import OrderedDict, Counter
import gzip
import json
from pathlib import Path

from collect import (HERE, NAMES, SLOTS, PAGE, Tape, identities, counts,
                     sha, encode, observe_file)
from prefixscope import Row
from decision import caps_check


def gap_plan():
    digest = sha((HERE / "gap-protocol.md").read_bytes())
    if digest != (HERE / "gap-protocol.sha256").read_text("ascii").split()[0]:
        raise ValueError("gap protocol changed")
    return digest


def gap_tape(obs: Tape, page: int, caps):
    caps_check(obs, page, caps)
    if len(caps) != 2 or obs.block == page:
        raise ValueError("requires two capacities and a coarser observation")
    g = obs.block // page
    first, last = (caps[0]+caps[1]+1)//2, caps[1]
    assigned, recent, entries = {}, {}, []
    clock = serial = 0
    stats = Counter(fresh=0, reuse_after_gap=0, known=0)

    def tag(parent, child):
        # Coarse prefix IDs are global. Every additional group is chosen only
        # among children of this very same prefix, including for short tails.
        nonlocal serial
        queue = recent.setdefault(parent, OrderedDict())
        if child in assigned:
            chosen = assigned[child]
            stats["known"] += 1
        else:
            while queue and clock-next(iter(queue.values())) > last:
                queue.popitem(last=False)
            if queue and clock-next(iter(queue.values())) >= first:
                chosen = next(iter(queue))
                stats["reuse_after_gap"] += 1
            else:
                serial += 1
                chosen = serial
                stats["fresh"] += 1
            if child is not None:
                assigned[child] = chosen
        queue[chosen] = clock
        queue.move_to_end(chosen)
        return chosen

    for order, (n, path) in enumerate(identities(obs)):
        parent, keys = 0, []
        for child in path:
            keys.append((tag(parent, child), child))
            parent = child
        if n//page % g:
            keys.append((tag(parent, None), -1))
        entries.append((tuple(keys), n, order))
        clock += (n+page-1)//page

    # Sort by group then observed child. Complete siblings in a group
    # coincide for g-1 pages. A short tail sorts before complete siblings.
    entries.sort()
    prev, prev_depth, rows = (), 0, []
    for keys, n, index in entries:
        shared = 0
        for left, right in zip(prev, keys):
            if left[0] != right[0]:
                break
            if left[1] != right[1] or left[1] < 0:
                shared += g-1
                break
            shared += g
        depth = n//page
        rows.append(Row(index, n, min(shared, depth, prev_depth)))
        prev, prev_depth = keys, depth
    fine = Tape(page, tuple(rows))
    if fine.coarsen(obs.block).canonical_bytes() != obs.canonical_bytes():
        raise ValueError("constructed fine identities violate the observation")
    return fine, dict(stats)


def collect(name, reference, out=None):
    obs = observe_file(name)
    fine, stats = gap_tape(obs, PAGE, SLOTS)
    if out is not None:
        fine.export(out)
    row = {"observation": sha(obs.canonical_bytes()), "path": sha(fine.canonical_bytes()),
           "plan": gap_plan(), "stats": stats, "hits": {}}
    values = []
    for cap in SLOTS:
        hit = counts(fine, cap, reference)
        if len(hit) != len(obs.rows):
            raise ValueError("incomplete replay")
        row["hits"][str(cap)] = hit
        values.append(hit)
        print(name, cap, len(hit), "requests", sum(hit), "hits", flush=True)
    if any(not 0 <= b-a <= SLOTS[1]-SLOTS[0] for a,b in zip(*values, strict=True)):
        raise ValueError("invalid expansion")
    print(name, "paired increase", sum(values[1])-sum(values[0]), "pages", flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=NAMES, nargs="+", default=NAMES)
    p.add_argument("--reference", action="store_true", help="use vLLM 0.9.2 CPU metadata path")
    p.add_argument("--record", type=Path, help="new directory for independent reference results")
    p.add_argument("--export", type=Path, help="new directory for fine .pst.gz files")
    a = p.parse_args()
    if a.record:
        if not a.reference:
            p.error("--record requires --reference")
        a.record.mkdir(parents=True, exist_ok=False)
    if a.export:
        a.export.mkdir(parents=True, exist_ok=False)
    for name in a.only:
        dest = a.export/(name+".pst.gz") if a.export else None
        raw = encode(collect(name, a.reference, dest))
        path = (a.record or HERE/"gap-counts") / (name+".json.gz")
        if a.record:
            with path.open("xb") as f:
                f.write(gzip.compress(raw, compresslevel=6, mtime=0))
        elif gzip.decompress(path.read_bytes()) != raw:
            raise ValueError(f"different gap replay for {name}")
    print("Recorded" if a.record else "Verified", len(a.only), "gap traces")


if __name__ == "__main__":
    main()
