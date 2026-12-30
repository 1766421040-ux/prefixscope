"""Prove a physical target, disprove it, or exhibit two opposite replays.

A completion is only a witness. Neither its hit rate nor its expansion
benefit is assumed to be an extremum of the physical queue.
"""
from __future__ import annotations
import argparse
from fractions import Fraction
import json
from pathlib import Path
from collect import Tape, completion, counts, sha
from prefixscope import hit_pages, required_hits, read_trace
from prefixscope.pool import slot_ranks
from prefixscope.trace import integer


def classify(bounds, witnesses, need):
    low, high = bounds
    if not witnesses or low > high or not all(low <= w <= high for w in witnesses):
        raise ValueError("physical witness outside proven interval")
    if low >= need:
        return "guaranteed"
    if high < need:
        return "impossible"
    if min(witnesses) < need <= max(witnesses):
        return "both"
    return "open"


def caps_check(obs, page, caps):
    integer(page, "page", 1)
    if obs.block % page:
        raise ValueError("page width must divide observed block width")
    if not 1 <= len(caps) <= 2:
        raise ValueError("supply one capacity or two increasing capacities")
    for cap in caps:
        integer(cap, "capacity", 1)
    if len(caps) == 2 and caps[1] <= caps[0]:
        raise ValueError("expansion requires a strictly larger pool")
    if any(not 0 < r.tokens <= page * caps[0] for r in obs.rows):
        raise ValueError("each prompt must be positive and fit into the first capacity")


def bands(obs, page, caps):
    # Both bound stacks are monotone in prefix sharing, even though the
    # physical policy is not. See tests/slot/PROOF.md sections 3-5.
    rows = [[[], []] for _ in caps]
    for side in range(2):
        for band in slot_ranks(obs, page, lower=(side == 0)):
            for cap, pair in zip(caps, rows):
                pair[side].append(hit_pages(band, cap))
    return rows


def gain_limits(first, second, change):
    """Bounds on the *same* request stream as capacity increases."""
    a, b = first
    c, d = second
    if len({len(a), len(b), len(c), len(d)}) != 1:
        raise ValueError("unpaired requests")
    crude = [max(0, sum(c)-sum(b)), min(len(a)*change, sum(d)-sum(a))]
    linked = [sum(max(0, y-x) for x, y in zip(b, c)),
              sum(min(change, y-x) for x, y in zip(a, d))]
    if not 0 <= crude[0] <= linked[0] <= linked[1] <= crude[1]:
        raise ValueError("incorrect expansion limits")
    return crude, linked


def checked_array(row, n):
    if type(row) is not list or len(row) != n or any(type(i) is not int or i < 0 for i in row):
        raise ValueError("invalid physical hit array")
    return row


def panel(limit, path_values, thresholds, tokens, page):
    verdicts = {}
    for threshold in thresholds:
        need = required_hits(threshold, tokens, page)
        verdicts[str(threshold)] = {"required_pages": need,
                                   "status": classify(limit, path_values, need)}
    return {"bound_pages": limit, "witness_pages": path_values, "targets": verdicts}


def analyze(obs, page, caps, goals, gains=(), *, receipt=None, reference=False, export=None):
    caps_check(obs, page, caps)
    if not goals or (gains and len(caps) != 2):
        raise ValueError("specify goals and, for gains, an expansion")
    tokens = obs.tokens
    for value in (*goals, *gains):
        required_hits(value, tokens, page)
    n = len(obs.rows)
    shares = tuple(dict.fromkeys((0, obs.block//page-1)))
    paths = {}
    obs_sha = sha(obs.canonical_bytes())
    if receipt is not None:
        if reference or receipt["observation"] != obs_sha or set(receipt["streams"]) != set(map(str, shares)):
            raise ValueError("wrong receipt or mode")
    limits = bands(obs, page, caps)
    out = {"observation_sha256": obs_sha, "requests": n, "input_tokens": tokens,
           "page": page, "block": obs.block, "shares": list(shares),
           "path_sha256": [], "levels": {}}
    if export:
        export = Path(export)
        export.mkdir(exist_ok=False, parents=True)
        obs.export(export / "observed.pst.gz")
    for share in shares:
        candidate = completion(obs, share, page)
        path_sha = sha(candidate.canonical_bytes())
        out["path_sha256"].append(path_sha)
        if export:
            candidate.export(export / f"share-{share}.pst.gz")
        if receipt is not None:
            archived = receipt["streams"][str(share)]
            if set(archived) != {"path", *map(str, caps)} or archived["path"] != path_sha:
                raise ValueError("receipt is for a different completion")
        streams = []
        for cap, (lo, hi) in zip(caps, limits):
            values = (counts(candidate, cap, reference) if receipt is None else archived[str(cap)])
            checked_array(values, n)
            for i, (a, x, b) in enumerate(zip(lo, values, hi, strict=True)):
                if not 0 <= a <= x <= b:
                    raise ValueError(f"out of bounds at position {i+1}")
            streams.append(values)
        paths[share] = streams

    for j, (cap, limit) in enumerate(zip(caps, limits)):
        values = [sum(paths[s][j]) for s in shares]
        out["levels"][str(cap)] = panel(list(map(sum, limit)), values, goals, tokens, page)
    if len(caps) == 2:
        step = caps[1] - caps[0]
        crude, linked = gain_limits(*limits, step)
        deltas = []
        for share in shares:
            small, large = paths[share]
            if any(not 0 <= y-x <= step for x, y in zip(small, large, strict=True)):
                raise ValueError("nonphysical change in per-request hits")
            deltas.append(sum(large)-sum(small))
        out["gain"] = panel(linked, deltas, gains, tokens, page)
        out["gain_from_totals"] = panel(crude, deltas, gains, tokens, page)
    if export:
        with (export/"decision.json").open("x", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--block", type=int, help="required for JSONL, omit for PST")
    p.add_argument("--coarsen", type=int, help="forget observations before producing any witness")
    p.add_argument("--page", type=int, default=16)
    p.add_argument("--capacity", type=int, required=True)
    p.add_argument("--expand-to", type=int)
    p.add_argument("--goals", type=Fraction, nargs="+", default=[Fraction(2,5)])
    p.add_argument("--gains", type=Fraction, nargs="+", default=[])
    p.add_argument("--export", type=Path, help="write coarse and fine tapes to a NEW directory")
    p.add_argument("--reference", action="store_true", help="use pinned upstream metadata path")
    a = p.parse_args()
    try:
        if str(a.file).endswith((".pst.gz", ".pst")):
            if a.block is not None:
                raise ValueError("PST already specifies observation width")
            obs = Tape.load(a.file)
        else:
            if a.block is None:
                raise ValueError("provide --block for JSONL")
            obs = read_trace(a.file, a.block)
        obs = obs.coarsen(obs.block if a.coarsen is None else a.coarsen)
        caps = [a.capacity] if a.expand_to is None else [a.capacity, a.expand_to]
        res = analyze(obs, a.page, caps, a.goals, a.gains, export=a.export, reference=a.reference)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
