"""Enumerate unlabeled fine prefix trees for short, cold-start traces.

Each request retains its original index and length. At a given parent, entries
known to reach the same next complete observation must stay together. Before
that boundary other bundles may form any partition. At the boundary each
observed bundle is a distinct child. No alphabet limit is assumed.
"""
from __future__ import annotations
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

from collect import Tape, counts, sha
from decision import caps_check
from prefixscope import observe, read_trace, required_hits
from prefixscope.trace import integer


def partitions(units):
    """Every partition once, in first-use order. A unit is an inseparable tuple."""
    bins = []

    def place(pos):
        if pos == len(units):
            yield tuple(tuple(sorted(b)) for b in bins)
            return
        group = units[pos]
        for i in range(len(bins)):
            bins[i].extend(group)
            yield from place(pos + 1)
            del bins[i][-len(group):]
        bins.append(list(group))
        yield from place(pos + 1)
        bins.pop()

    yield from place(0)


def patterns(obs, page):
    """Yield tuples of request paths. Each label is its class's lowest request ID."""
    if len(obs.rows) > 14 or sum(r.tokens//page for r in obs.rows) > 96:
        raise ValueError("tiny search accepts at most 14 requests and 96 complete pages in total")
    symbols = list(obs.symbols())
    depth = [r["input_length"]//page for r in symbols]
    hashes = [tuple(r["hash_ids"]) for r in symbols]
    g = obs.block//page
    height = max(depth)
    paths = [[] for _ in depth]

    def children(parent, d):
        groups = {}
        b = (d-1)//g
        for i in parent:
            if depth[i] < d:
                continue
            # Short tails have no observed value at the next boundary.
            key = hashes[i][:b+1] if len(hashes[i]) > b else ("tail", i)
            groups.setdefault(key, []).append(i)
        units = tuple(tuple(v) for v in groups.values())
        if d % g == 0:
            yield units
        else:
            yield from partitions(units)

    def layer(groups, d, k, current):
        if k == len(groups):
            yield current
            return
        for new in children(groups[k], d):
            yield from layer(groups, d, k+1, current + new)

    def descend(groups, d):
        if d > height:
            yield tuple(tuple(row) for row in paths)
            return
        for new in layer(groups, d, 0, ()):
            for group in new:
                for i in group:
                    paths[i].append(group[0]+1)
            yield from descend(new, d+1)
            for group in new:
                for i in group:
                    paths[i].pop()

    yield from descend((tuple(range(len(depth))),), 1)


def events(paths, lengths):
    return [dict(input_length=n, hash_ids=list(ids)) for n, ids in zip(lengths, paths, strict=True)]


def observations(worlds):
    """A test asks for equality of two full prefixes at a single page depth."""
    n = len(worlds[0])
    size = (1 << len(worlds)) - 1
    masks = {}
    for i, j in combinations(range(n), 2):
        for d in range(min(len(worlds[0][i]), len(worlds[0][j]))):
            mask = sum(1 << k for k, world in enumerate(worlds)
                       if world[i][d] == world[j][d])
            if mask not in (0, size):
                masks.setdefault(mask, (i+1, j+1, d+1))
    return masks


def minimax(worlds, passes):
    """Optimal worst-case number of binary comparisons for one target, or fail closed."""
    if len(worlds) != len(passes) or not passes:
        raise ValueError("empty or misaligned decision table")
    if len(worlds) > 64:
        raise ValueError("equality trees require at most 64 patterns; omit --questions")
    good = sum(1 << k for k, b in enumerate(passes) if b)
    choices = observations(worlds)

    @lru_cache(None)
    def solve(group):
        if solve.cache_info().misses > 50000:
            raise ValueError("decision search reached 50,000 subsets; omit --questions")
        yes = group & good
        if not yes or yes == group:
            return 0, {"met": bool(yes), "patterns": group.bit_count()}
        best = None
        for mask, (i, j, depth) in choices.items():
            same, diff = group & mask, group & ~mask
            if not same or not diff:
                continue
            a, left = solve(same)
            b, right = solve(diff)
            cost = 1 + max(a, b)
            if best is None or cost < best[0]:
                best = (cost, {"requests": [i, j], "depth_pages": depth,
                               "same": left, "different": right})
        if best is None:
            raise ValueError("two indistinguishable trees had different outcomes")
        return best

    cost, tree = solve((1 << len(worlds))-1)
    return {"worst_case": cost, "informative_tests": len(choices), "tree": tree}


def solve(obs, page, capacity, goal, *, questions=False, reference=False,
          limit=5000, show=False, export=None):
    caps_check(obs, page, [capacity])
    integer(limit, "pattern limit", 1)
    required = required_hits(goal, obs.tokens, page)
    lengths = [0] * len(obs.rows)
    for r in obs.rows:
        lengths[r.order] = r.tokens
    obs = obs.coarsen(obs.block)
    fingerprint = sha(obs.canonical_bytes())
    hist, representatives = Counter(), {}
    worlds, passes, table = [], [], []
    for k, world in enumerate(patterns(obs, page), 1):
        if k > limit:
            raise ValueError(f"more than {limit} patterns; no exact conclusion")
        if questions and k > 64:
            raise ValueError("equality trees require at most 64 patterns; omit --questions")
        raw = events(world, lengths)
        fine = observe(raw, page)
        if sha(fine.coarsen(obs.block).canonical_bytes()) != fingerprint:
            raise ValueError("non-equivalent completion")
        hits = counts(fine, capacity, False)
        if reference and counts(fine, capacity, True) != hits:
            raise ValueError("upstream replay differs")
        total = sum(hits)
        hist[total] += 1
        label = "met" if total >= required else "missed"
        representatives.setdefault(label, raw)
        if questions:
            worlds.append(world)
            passes.append(total >= required)
        if show:
            table.append({"paths": world, "hits": hits, "total": total})
    if not hist:
        raise ValueError("empty search space")
    status = ("both" if len(representatives) == 2 else
              "guaranteed" if "met" in representatives else "impossible")
    result = {"requests": len(obs.rows), "tokens": obs.tokens, "page": page,
              "block": obs.block, "observation_sha256": fingerprint, "capacity": capacity,
              "required_pages": required, "goal": str(goal), "status": status,
              "patterns": sum(hist.values()), "possible_hit_pages": sorted(hist),
              "pattern_counts": {str(k): hist[k] for k in sorted(hist)}}
    if questions:
        result["queries"] = minimax(worlds, passes)
    if show:
        result["table"] = table
    if export:
        out = Path(export)
        out.mkdir(parents=True, exist_ok=False)
        obs.export(out / "observed.pst.gz")
        for name, rows in representatives.items():
            with (out / (name + ".jsonl")).open("x", encoding="utf-8") as f:
                for row in rows:
                    print(json.dumps(row, sort_keys=True), file=f)
        (out / "verdict.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--block", type=int, help="specify for JSONL")
    p.add_argument("--coarsen", type=int)
    p.add_argument("--page", type=int, required=True)
    p.add_argument("--capacity", type=int, required=True)
    p.add_argument("--goal", type=Fraction, required=True)
    p.add_argument("--limit", type=int, default=5000)
    p.add_argument("--questions", action="store_true", help="exact minimax comparison tree")
    p.add_argument("--reference", action="store_true", help="also compare every path to upstream")
    p.add_argument("--show", action="store_true", help="print every pattern and its hits")
    p.add_argument("--export", type=Path, help="write one symbolic example per outcome to a fresh folder")
    a = p.parse_args()
    try:
        if str(a.file).endswith((".pst.gz", ".pst")):
            if a.block is not None:
                raise ValueError("PST already fixes block size")
            obs = Tape.load(a.file)
        else:
            if a.block is None:
                raise ValueError("specify --block for JSONL")
            obs = read_trace(a.file, a.block)
        if a.coarsen is not None:
            obs = obs.coarsen(a.coarsen)
        res = solve(obs, a.page, a.capacity, a.goal, questions=a.questions, reference=a.reference,
                    limit=a.limit, show=a.show, export=a.export)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
