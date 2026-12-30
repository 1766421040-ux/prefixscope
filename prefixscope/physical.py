"""Independent serial metadata replay for a fully observed prefix trace."""
from __future__ import annotations
from collections import OrderedDict
from typing import Iterator

from .engine import required_hits
from .layout import hierarchy
from .trace import Tape, integer


def identities(tape: Tape) -> Iterator[tuple[int, tuple[int, ...]]]:
    """Give each whole prefix a distinct positive ID, expanding one request at a time."""
    parent, depth, ends = hierarchy(tape.rows, lambda n:n//tape.block)
    start = [0] * len(parent)
    next_id = 1
    for i in range(1, len(parent)):
        start[i] = next_id
        next_id += depth[i] - depth[parent[i]]
    lengths = [0] * len(ends)
    for row in tape.rows:
        lengths[row.order] = row.tokens
    for n, leaf in zip(lengths, ends):
        segments = []
        while leaf:
            segments.append(range(start[leaf], start[leaf]+depth[leaf]-depth[parent[leaf]]))
            leaf = parent[leaf]
        path = tuple(x for part in reversed(segments) for x in part)
        if len(path) != n//tape.block:
            raise ValueError("incorrect number of block keys")
        yield n, path


def replay(tape: Tape, page: int, capacity: int, *, trace=False):
    """Yield integer page hits, or (hits, MRU instance/key pairs) with trace=True.

    slots keeps release order. copies keeps allocation order *within a key*.
    Reusing a copy changes release order only. A fresh identity denotes a
    new allocation even when backing memory would reuse an existing slot.
    """
    integer(page, "page", 1)
    integer(capacity, "capacity", 1)
    if tape.block != page:
        raise ValueError("exact replay needs a log at page resolution")
    if any(not 0 < r.tokens <= capacity*page for r in tape.rows):
        raise ValueError("each prompt must be positive and fit in the usable pool")
    slots, copies, clock = OrderedDict(), {}, 0
    for length, path in identities(tape):
        size = (length+page-1)//page
        batch = []
        for i in range(size-1):
            key = path[i]
            index = copies.get(key)
            if not index:
                break
            ident = next(iter(index))
            batch.append((ident, slots.pop(ident)))
        hits = len(batch)
        while len(slots) + size > capacity:
            victim, old = slots.popitem(last=False)
            if old is not None:
                del copies[old][victim]
                if not copies[old]:
                    del copies[old]
        for i in range(hits,size):
            clock += 1
            key = path[i] if i<len(path) else None
            if key is not None:
                if key not in copies:
                    copies[key] = OrderedDict()
                copies[key][clock] = None
            batch.append((clock,key))
        slots.update(reversed(batch))
        if trace:
            yield hits, list(reversed(slots.items()))
        else:
            yield hits


def exact(tape, page, capacity, goal):
    need = required_hits(goal,tape.tokens,page)
    count = sum(replay(tape,page,capacity))
    return dict(model="serial full-attention prefill, earliest-inserted duplicate first",
                requests=len(tape.rows), input_tokens=tape.tokens, page=page, log_block=tape.block,
                decision=dict(capacity_usable_slots=capacity,target=str(goal),required_hits_pages=need,
                              status="met" if count>=need else "missed",
                              hits_pages=count,hit_tokens=count*page,
                              input_fraction=count*page/tape.tokens))
