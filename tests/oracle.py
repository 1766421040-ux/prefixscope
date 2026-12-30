"""An independent, deliberately small oracle for serial prefix caches.

No imports from the production analyzer. A symbol means one complete fine page.
Cache keys are tuples of *all* path symbols up through a page. This code
counts reusable pages, not tokens. It is not meant for production traces.
"""
from dataclasses import dataclass
from itertools import product
from typing import Optional, Tuple


Path = Tuple[int, ...]
Trace = Tuple[Path, ...]
Observation = Tuple[Tuple[int, Path], ...]
Matrix = Tuple[Tuple[int, ...], ...]


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _freeze(paths):
    trace = tuple(tuple(path) for path in paths)
    for row in trace:
        for label in row:
            _integer(label, "page label")
    return trace


def observe(paths, g):
    """Read only lengths and complete coarse children, numbered per parent.

    Both the physical symbols and the identities of incomplete coarse blocks
    disappear. A later use of a local ID beneath another parent implies
    nothing about the child at the first parent.
    """
    _integer(g, "g", 1)
    children, rows = {}, []
    for row in _freeze(paths):
        parent = ()
        for i in range(0, len(row) - g + 1, g):
            names = children.setdefault(parent, {})
            block = row[i:i+g]
            parent += (names.setdefault(block, len(names)),)
        rows.append((len(row), parent))
    return tuple(rows)


def _pages(trace):
    return tuple(tuple(row[:d] for d in range(1, len(row) + 1)) for row in trace)


def _bounded_replay(pages, capacity):
    """Direct bounded replay. No ranks or unbounded stack-distance calculation."""
    resident = ()
    for row in pages:
        # A request probes the *old* cache, then replaces its MRU prefix.
        hits = 0
        for page in row:
            if page not in resident:
                break
            hits += 1
        yield hits
        resident = (row + tuple(page for page in resident if page not in row))[:capacity]


def replay(paths, capacity):
    """Cold start; one old-cache hit count per request. Capacity can be zero."""
    _integer(capacity, "capacity")
    return tuple(_bounded_replay(_pages(_freeze(paths)), capacity))


def history_replay(paths, capacity):
    """Independent check: rescan past requests backwards, first occurrences only."""
    _integer(capacity, "capacity")
    pages = _pages(_freeze(paths))
    result = []
    for i, current in enumerate(pages):
        by_recency = {}
        for previous in reversed(pages[:i]):
            for page in previous:
                by_recency[page] = None
        selected = set(tuple(by_recency)[:capacity])
        result.append(sum(page in selected for page in current))
    return tuple(result)


def _matrix(trace):
    pages = _pages(trace)
    last = sum(map(len, trace))
    return tuple(zip(*(_bounded_replay(pages, c) for c in range(last + 1))))


def matrix(paths):
    """Rows index requests. Columns range from zero to total complete pages."""
    return _matrix(_freeze(paths))


def fine_traces(lengths):
    """All ordered prefix trees consistent with the given request lengths.

    Existing siblings are named 0..d-1 in order of first occurrence. When
    extending a request, the legal choices are those siblings or a new d.
    No equality across unrelated parents is observed by either cache model.
    """
    lengths = tuple(_integer(v, "length") for v in lengths)
    history = []

    def extend(i, prefix):
        if i == len(lengths):
            yield tuple(history)
        elif len(prefix) == lengths[i]:
            history.append(prefix)
            yield from extend(i+1, ())
            history.pop()
        else:
            depth = len(prefix)
            seen = {p[depth] for p in history
                    if len(p) > depth and p[:depth] == prefix}
            for child in range(len(seen)+1):
                yield from extend(i, prefix+(child,))

    yield from extend(0, ())


@dataclass(frozen=True)
class Band:
    low: Matrix
    high: Matrix
    low_witness: Optional[Trace]
    high_witness: Optional[Trace]
    cardinality: int


def _extreme(results, op):
    # Compute componentwise extrema first. Do not assume one trace attains all.
    rows = tuple(tuple(map(op, zip(*per_request))) for per_request in zip(*results.values()))
    witness = next((trace for trace, table in results.items() if table == rows), None)
    return rows, witness


def _classes(lengths, g):
    _integer(g, "g", 1)
    buckets = {}
    for trace in fine_traces(lengths):
        key = observe(trace, g)
        buckets.setdefault(key, {})[trace] = _matrix(trace)
    return buckets.items()


def _to_band(alternatives):
    lo, lw = _extreme(alternatives, min)
    hi, hw = _extreme(alternatives, max)
    return Band(lo, hi, lw, hw, len(alternatives))


def by_lengths(lengths, g):
    """Yield each exact observation and the attainable envelopes in that class."""
    for key, alternatives in _classes(lengths, g):
        yield key, _to_band(alternatives)


def iter_groups(n=3, max_depth=4, g=2):
    """Stream groups. The working set covers one length vector at a time."""
    _integer(n, "n")
    _integer(max_depth, "max_depth")
    _integer(g, "g", 1)
    for lengths in product(range(max_depth+1), repeat=n):
        yield from by_lengths(lengths, g)


def groups(n=3, max_depth=4, g=2):
    """Lookup view over iter_groups; prefer the stream for larger checks."""
    return dict(iter_groups(n, max_depth, g))


def validate(evaluate=None, *, n=3, max_depth=4, g=2):
    """Compare an optional evaluate(observation, g) -> (low, high) adapter.

    Both returned matrices must index requests then capacity, 0..sum(lengths).
    Every cell counts complete *fine* pages. The callback gets no fine path.
    The independent witnesses must reach both matrices simultaneously.
    """
    counts = {"requests": n, "max_depth": max_depth, "g": g,
              "fine_classes": 0, "observations": 0, "nontrivial_bands": 0,
              "request_capacity_cells": 0, "history_checks": 0}
    for obs, band in iter_groups(n, max_depth, g):
        counts["fine_classes"] += band.cardinality
        counts["observations"] += 1
        counts["nontrivial_bands"] += band.low != band.high
        counts["request_capacity_cells"] += sum(map(len, band.low))
        for witness, table in ((band.low_witness, band.low), (band.high_witness, band.high)):
            if witness is None or observe(witness, g) != obs:
                raise AssertionError(("no simultaneous witness", obs, table))
            for capacity, column in enumerate(zip(*table)):
                if history_replay(witness, capacity) != column:
                    raise AssertionError(("history mismatch", obs, capacity, witness))
                counts["history_checks"] += 1
        if evaluate is not None:
            result = tuple(tuple(tuple(row) for row in mat) for mat in evaluate(obs, g))
            if result != (band.low, band.high):
                raise AssertionError({"observation": obs, "g": g,
                                      "expected": band, "actual": result})
    return counts


def outer(band, before, after):
    """Safe sum of per-request bounds, without assuming attainability."""
    gap = after - before
    if gap < 0:
        raise ValueError("an expansion cannot shrink capacity")
    bounds = tuple(zip(band.low, band.high))
    return (sum(max(0, lo[after] - hi[before]) for lo, hi in bounds),
            sum(min(gap, hi[after] - lo[before]) for lo, hi in bounds))


def gain_cases(n=3, max_depth=4, g=2):
    """True attainable min/max of a single-trace gain, for every pair a < b.

    The same completion supplies both entries in each subtraction. Cases are
    streamed by observation. The final two entries of each row are the outer
    bound and the actual attainable min/max.
    """
    _integer(n, "n")
    _integer(max_depth, "max_depth")
    _integer(g, "g", 1)
    for lengths in product(range(max_depth+1), repeat=n):
        size = sum(lengths)
        for key, alternatives in _classes(lengths, g):
            band = _to_band(alternatives)
            totals = tuple(tuple(map(sum, zip(*table))) for table in alternatives.values())
            for a in range(size):
                for b in range(a+1,size+1):
                    gains = tuple(h[b]-h[a] for h in totals)
                    yield key, a, b, outer(band,a,b), (min(gains),max(gains))


def validate_gains(evaluate=None, *, n=3, max_depth=4, g=2):
    """Verify all expansion bounds; optional evaluate(obs, g, a, b) -> pair."""
    stats = {"requests": n, "max_depth": max_depth, "g": g,
             "pairs": 0, "slack_low": 0, "slack_high": 0, "both_tight": 0}
    for obs, a, b, (lo,hi), (real_lo, real_hi) in gain_cases(n,max_depth,g):
        if not (0 <= lo <= real_lo <= real_hi <= hi <= n*(b-a)):
            raise AssertionError((obs, g, a, b, lo, hi, real_lo, real_hi))
        if evaluate is not None:
            result = tuple(evaluate(obs,g,a,b))
            if result != (lo, hi):
                raise AssertionError((obs, g, a, b, result, (lo,hi)))
        stats["pairs"] += 1
        stats["slack_low"] += lo < real_lo
        stats["slack_high"] += hi > real_hi
        stats["both_tight"] += lo == real_lo and hi == real_hi
    return stats
