"""Finite-state checks of the two cache envelopes and adjacent capacities.

Each letter is one full page. A final dot is one incomplete page. A full page's
logical key is the whole string down to that page, not its last letter.
Run with --check to compare with the neighboring state_results.json.
No engine, project code, third-party package or network access is needed.
"""
from __future__ import annotations

import argparse
from collections import deque
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

EMPTY = ""
TAIL = "."
SKIP = {EMPTY, TAIL}


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


def alphabet(depth):
    for n in range(1, depth + 1):
        for prefix in product("AB", repeat=n - 1):
            yield "".join(prefix) + TAIL
        for word in product("AB", repeat=n):
            yield "".join(word)


@lru_cache(maxsize=256)
def keys(request):
    require(request and TAIL not in request[:-1], request)
    full = tuple(request[:d] for d in range(1, len(request) + 1))
    return full[:-1] + (TAIL,) if request.endswith(TAIL) else full


def initial(capacity):
    return ((EMPTY, 0),) * capacity


def renumber(stack):
    """Keep only insertion order within each live logical key, oldest = 0."""
    # No operation compares creation times across different keys.
    return tuple((k, sum(v == k and t < age for v, t in stack)) for k, age in stack)


def resident(stack):
    return {k for k, _ in stack} - SKIP


@lru_cache(maxsize=8192)
def physical(stack, request, lookup="first"):
    """Explicit LRU free queue, touched hits, new seats and reverse release."""
    capacity = len(stack)
    path = keys(request)
    require(len(path) <= capacity, (stack, request))
    free = list(reversed(stack))  # LRU first, including unused slots.
    active = []
    for key in path[:-1]:
        copies = [item for item in free if item[0] == key]
        if not copies:
            break
        if lookup == "first":
            active.append(min(copies, key=lambda item: item[1]))
        elif lookup == "lru":  # deliberately different rule for a negative control
            active.append(copies[0])
        else:
            raise ValueError(lookup)
    hits = len(active)
    for item in active:
        free.remove(item)
    for key in path[hits:]:
        free.pop(0)
        # This is a new instance, even when its key was already present.
        active.append((key, capacity if key != TAIL else 0))
    free.extend(reversed(active))
    new = renumber(tuple(reversed(free)))
    ahead = set()
    for key, _ in new:
        if key not in SKIP:
            require(all(key[:j] in ahead for j in range(1, len(key))), (new, key))
            ahead.add(key)
    return new, hits


@lru_cache(maxsize=8192)
def ideal(stack, request, lower, shallow_first=True):
    path = keys(request)
    hits = 0
    for key in path[:-1]:
        if key not in stack:
            break
        hits += 1
    # Every dot is a distinct never-queried dummy, even though all print alike.
    labels = path[:-1] + (TAIL,) if lower else path
    new = list(stack)
    for key in reversed(labels) if shallow_first else labels:
        if key != TAIL and key in new:
            new.remove(key)
        new.insert(0, key)
    return tuple(new[:len(stack)]), hits


def start(capacity):
    return initial(capacity), (EMPTY,) * capacity, (EMPTY,) * capacity


def advance(state, request, lookup="first", shallow_first=True):
    pool, low, high = state
    pool, h = physical(pool, request, lookup)
    low, left = ideal(low, request, True, shallow_first)
    high, right = ideal(high, request, False, shallow_first)
    return (pool, low, high), (left, h, right)


@lru_cache(maxsize=8192)
def can_delete_one(small, large):
    return any(renumber(large[:j] + large[j + 1:]) == small for j in range(len(large)))


def graph(capacity, adjacent):
    depth = min(capacity, 3)
    requests = tuple(alphabet(depth))
    root = (initial(capacity), initial(capacity + 1)) if adjacent else start(capacity)
    queue = deque([(root, 0)])
    seen = {root}
    transitions = 0
    first = {"physical_strictly_above_lower": None, "physical_strictly_below_upper": None,
             "both_strict": None}
    while queue:
        state, distance = queue.popleft()
        for request in requests:
            transitions += 1
            if adjacent:
                small, a = physical(state[0], request)
                large, b = physical(state[1], request)
                require(0 <= b - a <= 1, (state, request, a, b))
                require(can_delete_one(small, large), (state, request, small, large))
                nxt = small, large
            else:
                nxt, (lo, hit, hi) = advance(state, request)
                pool, low, high = nxt
                require(lo <= hit <= hi, (state, request, lo, hit, hi))
                require((set(low) - SKIP) <= resident(pool) <= (set(high) - SKIP),
                        (state, request, nxt))
                for name, condition in zip(first, (lo < hit, hit < hi, lo < hit < hi)):
                    if condition and first[name] is None:
                        first[name] = distance + 1
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, distance + 1))
    require(transitions == len(requests) * len(seen), "incomplete graph")
    return {"capacity": capacity, "max_request_pages": depth, "request_types": len(requests),
            "reachable_states": len(seen), "transitions": transitions,
            **({"other_capacity": capacity + 1} if adjacent else {"min_requests": first})}


def example(capacity, requests, expected, *, lookup="first", shallow_first=True):
    state = start(capacity)
    triples = []
    for request in requests:
        before = state
        state, hits = advance(state, request, lookup, shallow_first)
        triples.append(list(hits))
    require(hits == expected, (requests, hits, expected))
    return {"capacity": capacity, "requests": list(requests), "lookup": lookup,
            "ideal_shallow_first": shallow_first, "hits_low_physical_high": triples,
            "before_last": {"physical_key_and_insertion_rank": [list(x) for x in before[0]],
                            "low": list(before[1]), "high": list(before[2])}}


def counterexamples():
    fine = ("PTA", "PSZ", "PTB", "PTBX", "PSZX")
    merged = ("PTB", *fine[1:])
    def observed(words):
        return [(len(w), [w[i:i+2] for i in range(0, len(w)-1, 2)]) for w in words]
    require(observed(fine) == observed(merged), "different coarse records")
    return {
        "strict_lower": example(2, ("A", "A."), (0, 1, 1)),
        "strict_upper": example(2, ("A", "B", "B", "A."), (0, 0, 1)),
        "both_strict": example(3, ("AB", "A", "A", "A", "AB."), (0, 1, 2)),
        "wrong_stack_order": example(2, ("A.", ".", "A."), (0, 1, 0), shallow_first=False),
        "wrong_duplicate_lookup": example(5, ("A", "A", "A", "B.", "A.", "A.", "A.", "B."),
                                          (1, 0, 1), lookup="lru"),
        "before_merging": example(6, fine, (2, 3, 3)),
        "after_merging": example(6, merged, (2, 2, 3)),
    }


def run():
    return {
        "schema": "prefix-pool-check-v1",
        "alphabet": ["A", "B"],
        "unmatchable_tail": TAIL,
        "empty_slot": EMPTY,
        "sandwich": [graph(c, False) for c in range(1, 5)],
        "adjacent_capacities": [graph(c, True) for c in range(1, 5)],
        "examples": counterexamples(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare against the included JSON")
    args = parser.parse_args()
    result = run()
    if args.check:
        path = Path(__file__).with_name("state_results.json")
        if json.loads(path.read_text(encoding="utf-8")) != result:
            parser.error("state graph or example results differ")
        for kind in ("sandwich", "adjacent_capacities"):
            print(kind, sum(r["reachable_states"] for r in result[kind]), "states,",
                  sum(r["transitions"] for r in result[kind]), "transitions")
        print("Matched all graphs and examples.")
    else:
        print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
