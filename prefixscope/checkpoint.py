"""Schedule one extra full-prefix identifier and consume its answer.

The optimizer concerns the uncertainty width of *unbounded* prompt hits on
the given requests, under worst-case answers. Finite-budget levels can be
audited after the answer arrives, but have no such optimality guarantee.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from .engine import Curve, Envelope, ranks
from .layout import canonical, hierarchy
from .trace import Row, Tape, _common, integer, observe


def _ratio(block: int, page: int):
    integer(block, "logging width", 1)
    integer(page, "page", 1)
    if block % page:
        raise ValueError("page must divide logging width")
    return block // page


@dataclass(frozen=True)
class Profile:
    """Lengths of alternatives except for one longest per coarse parent."""
    group: int
    by_depth: dict[int, Counter]

    @property
    def width(self) -> int:
        return sum(length * n for counts in self.by_depth.values()
                   for length, n in counts.items())

    def reduction(self, q: int) -> int:
        """Worst-answer reduction in total page-hit width at infinite capacity."""
        integer(q, "extra depth in pages", 1)
        d, k = divmod(q, self.group)
        return sum(n * min(k, length-k+1) for length, n in self.by_depth.get(d, {}).items()
                   if length >= k)

    def choose(self) -> tuple[int | None, int]:
        """Maximize guaranteed reduction. Break ties by earliest page.

        For one alternative of length r the contribution at depth k is
        max(0, min(k, r-k+1)). Sweep changes of the integer first differences.
        No array proportional to the number of pages is needed.
        """
        best_q, best_value = None, 0
        for d in sorted(self.by_depth):
            turns = Counter()
            for length, n in self.by_depth[d].items():
                turns[0] += n
                turns[(length+1)//2] -= n
                turns[(length+2)//2] -= n
                turns[length+1] += n
            prev = value = slope = 0
            for k in sorted(turns):
                value += (k-prev)*slope
                if value > best_value:
                    best_q, best_value = d*self.group+k, value
                slope += turns[k]
                prev = k
        return best_q, best_value


def profile(tape: Tape, page: int) -> Profile:
    g = _ratio(tape.block, page)
    if g == 1:
        return Profile(g, {})
    parent, depth, terminals = hierarchy(tape.rows, lambda n: n // tape.block)
    # A compressed-away node has one continuation and no terminals:
    # it cannot contribute uncertainty at infinite capacity.
    alternatives = defaultdict(list)
    for node in parent[1:]:
        alternatives[node].append(g-1)
    for r in tape.rows:
        tail = (r.tokens // page) % g
        if tail:
            alternatives[terminals[r.order]].append(tail)
    grouped = defaultdict(Counter)
    for node, lengths in alternatives.items():
        if len(lengths) > 1:
            lengths.remove(max(lengths))
            grouped[depth[node]].update(lengths)
    return Profile(g, dict(grouped))


def recommend(tape: Tape, page: int) -> dict:
    p = profile(tape, page)
    q, gain = p.choose()
    return {
        "objective": "minimax width of total prompt hits at unlimited capacity",
        "original_width_tokens": p.width*page,
        "checkpoint_tokens": q*page if q else None,
        "required_ids": sum(r.tokens >= q*page for r in tape.rows) if q else 0,
        "guaranteed_reduction_tokens": gain*page,
        "worst_remaining_width_tokens": (p.width-gain)*page,
        "finite_capacity_optimality": False,
    }


@dataclass(frozen=True)
class Cuts:
    group: int
    q: int

    def __post_init__(self):
        if integer(self.q, "checkpoint in pages", 1) % integer(self.group, "group", 1) == 0:
            raise ValueError("checkpoint must be strictly within a coarse block")

    def floor(self, depth: int) -> int:
        base = depth // self.group * self.group
        return self.q if base < self.q <= depth else base

    def next(self, depth: int) -> int:
        end = (depth // self.group + 1) * self.group
        return self.q if depth < self.q < end else end

    def extremes(self, rows: tuple[Row, ...], page: int) -> tuple[Tape, Tape]:
        order = canonical(rows, lambda n: self.floor(n // page))
        low = Tape(page, tuple(Row(*r) for r in order))
        upper = []
        prev_depth = 0
        for r in low.rows:
            depth = r.tokens // page
            same = min(prev_depth, depth, self.next(r.common)-1)
            upper.append(Row(r.order, r.tokens, same))
            prev_depth = depth
        return low, Tape(page, tuple(upper))


def simulate(fine: Tape, block: int, q: int) -> tuple[Tape, Tape]:
    """Expose one additional checkpoint on a fine reference, then forget the rest."""
    cuts = Cuts(_ratio(block, fine.block), q)
    masked = tuple(Row(r.order, r.tokens, cuts.floor(r.common)) for r in fine.rows)
    return cuts.extremes(masked, fine.block)


def answered(events: Iterable[dict], block: int, page: int, q: int, *,
             order: str = "arrival") -> tuple[Tape, Tape]:
    """Ingest a real supplementary field. No native fine identities required.

    At depth q the checkpoint_id is a label of the whole prefix. Require a
    bijective relation at that depth, consistent with every complete group.
    """
    cuts = Cuts(_ratio(block, page), q)
    events = list(events)
    base = observe(events, block, order=order)
    d = q // cuts.group
    if order != "file" and "timestamp" in events[0]:
        events = [e for i, e in sorted(enumerate(events),
                  key=lambda x: (x[1]["timestamp"], -x[0] if order == "reverse-ties" else x[0]))]
    edge_marker, marker_parent = {}, {}
    keys = []
    for i, event in enumerate(events):
        n = event["input_length"]
        prefix = tuple(event["hash_ids"][:n//block])
        if n < q*page:
            if "checkpoint_id" in event:
                raise ValueError(f"unexpected checkpoint_id on short request {i}")
            key = prefix
        else:
            marker = integer(event.get("checkpoint_id"), f"request {i}: checkpoint_id")
            if marker >= 1 << 64:
                raise ValueError("checkpoint_id must be an unsigned 64-bit integer")
            parent = prefix[:d]
            if marker_parent.setdefault(marker, parent) != parent:
                raise ValueError("checkpoint_id crosses distinct histories")
            if len(prefix) > d and edge_marker.setdefault(prefix[:d+1], marker) != marker:
                raise ValueError("same complete edge has different checkpoint_ids")
            key = parent + (marker,) + prefix[d:]
        keys.append((key, n, i))
    keys.sort()
    prev = ()
    rows = []
    for key, n, i in keys:
        j = _common(prev, key)
        depth = j*cuts.group if j <= d else q if j == d+1 else (j-1)*cuts.group
        rows.append(Row(i, n, depth))
        prev = key
    lo, hi = cuts.extremes(tuple(rows), page)
    if lo.coarsen(block) != base or hi.coarsen(block) != base:
        raise ValueError("inconsistent checkpoint answer")
    return lo, hi


def refined_envelope(low: Tape, high: Tape, *, reserve_last: bool = False) -> Envelope:
    """Materialize endpoint curves from the two tapes returned by answered or simulate."""
    if low.block != high.block or not low.tokens or low.tokens != high.tokens:
        raise ValueError("invalid endpoint metadata")
    return Envelope(low.block, low.tokens, Curve.build(ranks(low, reserve_last=reserve_last)),
                    Curve.build(ranks(high, reserve_last=reserve_last)))
