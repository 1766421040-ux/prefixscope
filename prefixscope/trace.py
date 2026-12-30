"""Normalize ordered prefix observations. No prompt content is reconstructed.

A tape records the order of requests, raw input lengths and, in lexicographic
path order, the number of complete blocks shared with the preceding path.
Labels after different histories denote distinct cache objects.
"""
from __future__ import annotations

import gzip
import json
import math
import struct
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple

from .layout import canonical

FORMAT = "prefixscope/1"


def integer(value: int, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _common(a, b) -> int:
    """Length of the common prefix. Equal paths and strict prefixes are common."""
    hi = min(len(a), len(b))
    if a[:hi] == b[:hi]:
        return hi
    lo = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid
    return lo


class Row(NamedTuple):
    order: int      # chronological position, zero-based
    tokens: int     # original input token count
    common: int     # common prefix, in complete observation blocks, with previous row


@dataclass(frozen=True)
class Tape:
    block: int
    rows: tuple[Row, ...]

    def __post_init__(self):
        integer(self.block, "block", 1)
        if not self.rows:
            raise ValueError("no requests")
        seen = bytearray(len(self.rows))
        prev_tokens = 0
        for r in self.rows:
            integer(r.order, "order")
            if r.order >= len(seen) or seen[r.order]:
                raise ValueError("request order must be a permutation of 0..n-1")
            seen[r.order] = 1
            integer(r.tokens, "input_length")
            integer(r.common, "shared length")
            if r.common * self.block > min(prev_tokens, r.tokens):
                raise ValueError("impossible shared prefix")
            if r.common == r.tokens // self.block and prev_tokens > r.tokens:
                raise ValueError("paths must be sorted, shorter prefixes first")
            prev_tokens = r.tokens

    @property
    def tokens(self):
        return sum(r.tokens for r in self.rows)

    def coarsen(self, block: int) -> Tape:
        """Forget within-group identities. Partial-group lengths still matter."""
        integer(block, "block", 1)
        if block % self.block:
            raise ValueError("new log block must be a multiple of the source block")
        g = block // self.block
        rows = (self.rows if g == 1 else
                tuple(Row(r.order, r.tokens, r.common // g) for r in self.rows))
        # Erase the ordering of now-hidden labels, even across sibling groups.
        ordered = canonical(rows, lambda n: n // block)
        return Tape(block, tuple(Row(*r) for r in ordered))

    def canonical_bytes(self) -> bytes:
        payload = [f"{FORMAT} {self.block}\n"]
        payload.extend(f"{i} {n} {c}\n" for i, n, c in self.rows)
        return "".join(payload).encode("ascii")

    def export(self, path: str | Path) -> None:
        """Deterministic compact interchange, suitable for offline verification."""
        data = self.canonical_bytes()
        dest = Path(path)
        if dest.suffix == ".gz":
            with dest.open("wb") as handle:
                with gzip.GzipFile(filename="", fileobj=handle, mode="wb", mtime=0) as z:
                    z.write(data)
        else:
            dest.write_bytes(data)

    @classmethod
    def load(cls, path: str | Path) -> Tape:
        source = Path(path)
        opener = gzip.open if source.suffix == ".gz" else open
        with opener(source, "rt", encoding="ascii") as handle:
            head = handle.readline().split()
            if len(head) != 2 or head[0] != FORMAT:
                raise ValueError("bad tape header")
            def parsed():
                for line_no, line in enumerate(handle, 2):
                    cells = line.split()
                    if len(cells) != 3:
                        raise ValueError(f"invalid row at line {line_no}")
                    yield Row(*map(int, cells))
            return cls(int(head[1]), tuple(parsed()))

    def resolve(self, page: int, share: int, *, drop_tail: bool = False) -> Tape:
        """Construct one compatible fine tape. 'drop_tail' is a flawed baseline.

        Distinct coarse siblings share the first 'share' fine pages. A tail is
        shared up to the same depth, then becomes private to its request.
        """
        integer(page, "page", 1)
        if self.block % page:
            raise ValueError("page must divide logged block")
        g = self.block // page
        if not 0 <= integer(share, "share") < g:
            raise ValueError(f"share must be in 0..{g-1}")
        if drop_tail and share:
            raise ValueError("drop-tail baseline uses zero shared interior pages")
        last = 0
        data = []
        for r in self.rows:
            n = r.tokens if not drop_tail else (r.tokens // self.block) * self.block
            depth = n // page
            common = min(last, depth, r.common * g + share)
            data.append(Row(r.order, n, common))
            last = depth
        return Tape(page, tuple(data))

    def symbols(self) -> Iterator[dict]:
        """Export a reproducible symbolic witness in arrival order, not text."""
        by_order = [None] * len(self.rows)
        prev = ()
        for label, r in enumerate(self.rows, 1):
            prev = prev[:r.common] + (label,) * (r.tokens // self.block - r.common)
            by_order[r.order] = {"input_length": r.tokens, "hash_ids": list(prev)}
        yield from by_order


def _sorted_tape(pairs: list, block: int, units: int = 1) -> Tape:
    pairs.sort()
    rows = []
    last = None
    for path, tokens, order in pairs:
        c = _common(last, path) // units if last is not None else 0
        rows.append(Row(order, tokens, c))
        last = path
    return Tape(block, tuple(rows))


def observe(events: Iterable[dict], block: int, *, order: str = "arrival") -> Tape:
    """Load Mooncake / Bailian-style events, one homogeneous model namespace.

    Accepts the exact number of complete tokens' block IDs plus at most one
    ID for a partial block, which is ignored. Missing complete IDs are errors.
    """
    integer(block, "block", 1)
    if order not in ("file", "arrival", "reverse-ties"):
        raise ValueError("order must be file, arrival, or reverse-ties")
    raw = []
    timestamped = None
    for i, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError(f"request {i}: expected an object")
        try:
            n = integer(event.get("input_length"), "input_length")
            ids = event.get("hash_ids")
            m, remainder = divmod(n, block)
            if not isinstance(ids, list) or not m <= len(ids) <= m + bool(remainder):
                raise ValueError(f"expected {m} complete IDs and at most one partial ID when not aligned")
            if any(type(x) is not int or not 0 <= x < 1 << 64 for x in ids):
                raise ValueError("IDs must be unsigned 64-bit integers")
            packed = struct.pack(f">{m}Q", *ids[:m])
            t = i
            if order != "file":
                exists = "timestamp" in event
                if timestamped is not None and timestamped != exists:
                    raise ValueError("cannot mix timed and untimed rows")
                timestamped = exists
                if exists:
                    t = event["timestamp"]
                    finite = (type(t) is int or (type(t) is float and math.isfinite(t))
                              or (type(t) is Decimal and t.is_finite()))
                    if not finite or t < 0:
                        raise ValueError("timestamp must be nonnegative and finite")
            raw.append((t, -i if order == "reverse-ties" else i, packed, n))
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"request {i}: {exc}") from exc
    raw.sort()
    pairs = [(path, n, i) for i, (_, _, path, n) in enumerate(raw)]
    del raw
    return _sorted_tape(pairs, block, 8).coarsen(block)


def read_events(stream):
    """Decimal JSON numbers retain timestamp order even near Unix epoch seconds."""
    for i, line in enumerate(stream, 1):
        if line.strip():
            try:
                yield json.loads(line, parse_float=Decimal)
            except InvalidOperation as error:
                raise ValueError(f"invalid decimal on input line {i}") from error


def read_trace(path: str | Path, block: int, *, order: str = "arrival") -> Tape:
    src = Path(path)
    opener = gzip.open if src.suffix == ".gz" else open
    with opener(src, "rt", encoding="utf-8") as f:
        return observe(read_events(f), block, order=order)
