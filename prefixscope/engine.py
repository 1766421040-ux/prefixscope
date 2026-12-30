"""Stack-distance replay on a compressed trie of complete prompt prefixes.

All capacities are answered from one pass. A consecutive interval [a,b] of
page ranks contributes max(0, min(C,b)-a+1) hits at any budget C.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Iterator

from .layout import hierarchy
from .trace import Tape, integer

# A sequence of inclusive rank intervals for one request, shallow first.
Bands = tuple[tuple[int, int], ...]


def hit_pages(bands: Bands, capacity: int) -> int:
    integer(capacity, "capacity")
    return sum(max(0, min(capacity, b) - a + 1) for a, b in bands)


class _Recency:
    """Fenwick buckets of page counts, indexed by reversed request time."""
    __slots__ = ("size", "tree")

    def __init__(self, requests: int):
        self.size = requests
        self.tree = [0] * (requests + 1)

    def move(self, owner: int, weight: int) -> None:
        index = self.size - owner
        while index <= self.size:
            self.tree[index] += weight
            index += index & -index

    def newer(self, owner: int) -> int:
        index = self.size - owner - 1
        count = 0
        while index:
            count += self.tree[index]
            index -= index & -index
        return count


def ranks(tape: Tape, *, reserve_last: bool = False) -> Iterator[Bands]:
    """Yield rank intervals before each lookup, in chronological order.

    Pages owned by any one previous request form a suffix of that request.
    Its intersection with the new path is a prefix of that suffix. The rank
    starts just after all strictly newer owners. Query before editing counts.
    """
    parent, depth, terminals = hierarchy(tape.rows, lambda n: n // tape.block)
    owner = [-1] * len(depth)
    recency = _Recency(len(terminals))
    exact_end = bytearray(len(terminals))
    if reserve_last:
        for r in tape.rows:
            exact_end[r.order] = bool(r.tokens and r.tokens % tape.block == 0)
    for now, leaf in enumerate(terminals):
        path = []
        node = leaf
        while node:
            old = owner[node]
            end = depth[node]
            # Several consecutive edges can have the same last touch.
            while node and owner[node] == old:
                owner[node] = now
                node = parent[node]
            if old >= 0:
                path.append((old, depth[node], end))
        bands = []
        eligible = depth[leaf] - exact_end[now]
        for old, start, end in reversed(path):
            width = min(end, eligible) - start
            if width > 0:
                above = recency.newer(old)
                if bands and bands[-1][1] == above:
                    bands[-1] = (bands[-1][0], above + width)
                else:
                    bands.append((above + 1, above + width))
        for old, start, end in path:
            recency.move(old, start - end)
        if leaf:
            recency.move(now, depth[leaf])
        yield tuple(bands)


@dataclass(frozen=True)
class Curve:
    """Integer page hits at every nonnegative integer capacity."""
    knots: tuple[int, ...]        # capacities where the *next* slope changes
    counts: tuple[int, ...]       # hits at each knot
    slopes: tuple[int, ...]       # additional hits per next page

    @classmethod
    def build(cls, stream: Iterable[Bands]) -> "Curve":
        changes: dict[int, int] = defaultdict(int)
        changes[0] = 0
        for bands in stream:
            for first, last in bands:
                changes[first-1] += 1
                changes[last] -= 1
        knots, counts, slopes = [], [], []
        prev = hits = slope = 0
        for cap in sorted(changes):
            if cap and not changes[cap]:
                continue
            hits += slope * (cap - prev)
            slope += changes[cap]
            prev = cap
            knots.append(cap)
            counts.append(hits)
            slopes.append(slope)
        return cls(tuple(knots), tuple(counts), tuple(slopes))

    def at(self, capacity: int) -> int:
        integer(capacity, "capacity")
        j = bisect_right(self.knots, capacity) - 1
        return self.counts[j] + (capacity - self.knots[j]) * self.slopes[j]

    def first(self, need: int) -> int | None:
        """Smallest capacity reaching 'need' page hits. None means unreachable."""
        integer(need, "required hits")
        if need == 0:
            return 0
        if self.counts[-1] < need:
            return None
        j = bisect_right(self.counts, need-1) - 1
        step = self.slopes[j]
        return self.knots[j] + (need - self.counts[j] + step - 1) // step

    def to_rows(self) -> list[list[int]]:
        return [list(k) for k in zip(self.knots, self.counts, self.slopes)]


def required_hits(goal: str | Fraction | float, tokens: int, page: int) -> int:
    """Rational comparison. A raw zero denominator is never a success."""
    integer(tokens, "input tokens", 1)
    integer(page, "page", 1)
    try:
        target = Fraction(str(goal))
    except (ValueError, ZeroDivisionError) as e:
        raise ValueError("goal must be a fraction in [0,1]") from e
    if not 0 <= target <= 1:
        raise ValueError("goal must lie in [0,1]")
    n, d = target.numerator * tokens, target.denominator * page
    return (n + d - 1) // d


@dataclass(frozen=True)
class Envelope:
    page: int
    tokens: int
    low: Curve
    high: Curve

    def decision(self, capacity: int, goal: str | Fraction | float) -> dict:
        needed = required_hits(goal, self.tokens, self.page)
        a, b = self.low.at(capacity), self.high.at(capacity)
        return {
            "capacity_pages": capacity,
            "target": str(goal),
            "required_hits_pages": needed,
            "status": "guaranteed" if a >= needed else "impossible" if b < needed else "undetermined",
            "hits_pages": [a, b],
            "hit_tokens": [a*self.page, b*self.page],
            "input_fraction": [a*self.page/self.tokens, b*self.page/self.tokens],
            "min_capacity_possible": self.high.first(needed),
            "min_capacity_guaranteed": self.low.first(needed),
        }


def envelope(observation: Tape, page: int, *, reserve_last: bool = False) -> Envelope:
    """Sharp bounds in the declared observation model, for every capacity."""
    integer(page, "page", 1)
    if not observation.tokens:
        raise ValueError("the total input length must be positive")
    lo = Curve.build(ranks(observation.resolve(page, 0), reserve_last=reserve_last))
    g = observation.block // page
    hi = lo if g == 1 else Curve.build(ranks(observation.resolve(page, g-1),
                                            reserve_last=reserve_last))
    return Envelope(page, observation.tokens, lo, hi)


def dominates(more: Bands, less: Bands) -> bool:
    """Test all capacities at once by matching successive page ranks.

    The k-th rank in 'more' must be no larger than the k-th in 'less'. Both
    sequences consist of increasing runs of slope one, so test run starts.
    """
    i = offset = 0
    for lo, hi in less:
        while lo <= hi:
            if i >= len(more):
                return False
            left, right = more[i]
            if left + offset > lo:
                return False
            advance = min(hi-lo+1, right-left+1-offset)
            offset += advance
            lo += advance
            if left + offset > right:
                i += 1
                offset = 0
    return True


def gain_bounds(low: Bands, high: Bands, before: int, after: int) -> tuple[int, int]:
    """Outer bounds on extra hits for a *single same* request on expansion.

    Bounds on levels do not imply bounds obtained by subtracting the two
    lower curves or the two upper curves. Only ranks in (before, after] can
    contribute, so a request can gain at most 'after - before' pages.
    """
    integer(before, "before")
    integer(after, "after")
    if after < before:
        raise ValueError("new capacity must be at least as large as the old one")
    certain = max(0, hit_pages(low, after) - hit_pages(high, before))
    possible = min(after - before, hit_pages(high, after) - hit_pages(low, before))
    return certain, possible


def expansion(observation: Tape, page: int, before: int, after: int, *,
              reserve_last: bool = False) -> dict:
    integer(page, "page", 1)
    low = ranks(observation.resolve(page, 0), reserve_last=reserve_last)
    high = ranks(observation.resolve(page, observation.block // page-1), reserve_last=reserve_last)
    left = right = 0
    for lo, hi in zip(low, high):
        x, y = gain_bounds(lo, hi, before, after)
        left += x
        right += y
    return {"from_pages": before, "to_pages": after,
            "extra_hit_tokens_outer": [left * page, right * page], "sharpness": "not guaranteed"}
