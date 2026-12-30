"""Independent finite enumeration for adding one whole-prefix observation.

A fine page is a single symbol, and each request has a fixed number of pages.
At a depth, disjoint bitmasks partition the requests still alive by prefix
identity. Refining that partition one depth at a time enumerates the trees.
This file has no dependency on the tested implementation, traces or models.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
from itertools import chain, product
import json
from pathlib import Path


def bits(mask):
    while mask:
        x = mask & -mask
        yield x
        mask ^= x


@lru_cache(None)
def partitions(mask):
    """Every set partition once, choosing the first element's entire class."""
    if not mask:
        return ((),)
    first = mask & -mask
    rest = mask ^ first
    out = []
    sub = rest
    while True:
        for tail in partitions(rest ^ sub):
            out.append((first | sub,) + tail)
        if sub == 0:
            return tuple(out)
        sub = (sub - 1) & rest


@lru_cache(None)
def next_columns(previous, active):
    return tuple(tuple(sorted(chain.from_iterable(choice))) for choice in
                 product(*(partitions(parent & active) for parent in previous)))


def trees(lengths):
    """Yield columns indexed by absolute depth, including a formal root at 0."""
    limit = max(lengths, default=0)
    active = [sum(1 << i for i, n in enumerate(lengths) if n >= d)
              for d in range(limit + 1)]
    trail = [(active[0],)]

    def visit(d):
        if d > limit:
            yield tuple(trail)
            return
        for classes in next_columns(trail[-1], active[d]):
            trail.append(classes)
            yield from visit(d + 1)
            trail.pop()
    yield from visit(1)


def unlimited_hits(tree):
    """Each class incurs just one cold visit, regardless of arrival order."""
    return sum(bin(mask).count("1") - 1 for level in tree[1:] for mask in level)


def bounded_hits(tree, capacity):
    """Explicit old-cache scan, then insert MRU path. For counterexamples only."""
    cache = ()
    total = 0
    for request in bits(tree[0][0]):
        row = tuple((d, group) for d, column in enumerate(tree[1:], 1)
                    for group in column if group & request)
        for key in row:
            if key not in cache:
                break
            total += 1
        cache = (row + tuple(key for key in cache if key not in row))[:capacity]
    return total


def observations(lengths, g, capacity=None):
    """Group completions by coarse identity and then by each possible answer.

    Each answer is an equivalence partition of live requests at the probe depth.
    Values are [lowest hit count, highest hit count, number of trees].
    """
    if type(g) is not int or g < 2 or not lengths or any(
            type(n) is not int or n < 0 for n in lengths):
        raise ValueError("positive number of nonnegative lengths and g >= 2 required")
    if capacity is not None and (type(capacity) is not int or capacity < 0):
        raise ValueError("capacity must be a nonnegative integer or None")
    results = {}
    for tree in trees(lengths):
        coarse = tree[::g]
        h = unlimited_hits(tree) if capacity is None else bounded_hits(tree, capacity)
        if coarse not in results:
            results[coarse] = [h, h, 0, {d*g+k: {} for d in range(len(coarse))
                                        for k in range(1, g)}]
        item = results[coarse]
        item[0] = min(item[0], h)
        item[1] = max(item[1], h)
        item[2] += 1
        for q, choices in item[3].items():
            answer = tree[q] if q < len(tree) else ()
            record = choices.setdefault(answer, [h, h, 0])
            record[0] = min(record[0], h)
            record[1] = max(record[1], h)
            record[2] += 1
    return results


def local_lists(lengths, coarse, g, d):
    """Derive local unknown branches solely from the observed coarse partition.

    The second field records all requests represented by one item. In particular
    repeated complete children have multiplicity one. Tails are per request.
    """
    if d >= len(coarse):
        return {}
    complete = coarse[d+1] if d+1 < len(coarse) else ()
    result = {}
    for parent in coarse[d]:
        group = [(g-1, child) for child in complete if child & parent]
        for request in bits(parent):
            n = lengths[request.bit_length()-1] - d*g
            if n < g:
                group.append((n, request))
        result[parent] = sorted(group, reverse=True)
    return result


def predicted_reduction(groups, k):
    return sum(min(k, n-k+1) for group in groups.values() for n, _ in group[1:]
               if n >= k)


def predicted_after_answer(groups, k, answer):
    """Formula for a fixed answer, stronger than only checking the worst case."""
    gain = 0
    for parent, items in groups.items():
        relevant = [part for part in answer if part & parent]
        if not relevant:
            continue
        longest_in_part = [max(n for n, flag in items if flag & part)
                           for part in relevant]
        gain += k * (sum(n >= k for n, _ in items) - len(relevant))
        gain += sum(n-k+1 for n in sorted(longest_in_part, reverse=True)[1:])
    return gain


def adverse_answer(groups, k):
    """A constructive answer of greatest residual width, including tie cases."""
    result = []
    for group in groups.values():
        if not group or group[0][0] < k:
            continue
        anchor = group[0][1]
        for length, requests in group[1:]:
            if length < k:
                continue
            if length - k + 1 < k:
                result.append(requests)
            else:
                anchor |= requests
        result.append(anchor)
    return tuple(sorted(result))


def require(condition, payload):
    if not condition:
        raise AssertionError(payload)


def as_requests(lengths, coarse, g):
    """Coarse request input for a caller-provided production adapter.

    Here a token is one fine page. Child symbols are rank numbers within a
    coarse depth, derived solely from the partition visible at that depth.
    """
    return [{"input_length": n,
             "hash_ids": [next(rank for rank, category in enumerate(layer)
                               if category & (1 << i))
                          for layer in coarse[1:n//g + 1]]}
            for i,n in enumerate(lengths)]


def audit(lengths, g, counts, evaluate=None):
    table = observations(lengths, g)
    counts["length_vectors"] += 1
    for coarse, (lo, hi, num, queries) in table.items():
        counts["fine_trees"] += num
        counts["observations"] += 1
        layers = [local_lists(lengths, coarse, g, d) for d in range(len(coarse))]
        w = sum(n for layer in layers for items in layer.values() for n, _ in items[1:])
        require(w == hi - lo, (lengths, coarse, "before", w, lo, hi))
        # The caller sees neither the fine paths nor the true widths.
        external = None if evaluate is None else evaluate(as_requests(lengths, coarse, g),g)
        for q, answers in queries.items():
            d, k = divmod(q, g)
            groups = layers[d]
            counts["probe_settings"] += 1
            counts["answers"] += len(answers)
            counts["positive_width"] += int(w > 0)
            counts["beyond_last_request"] += int(q > max(lengths))
            counts["interior_probes"] += int(d > 0 and q <= max(lengths))
            counts["mixed_long_short"] += int(any(any(n >= k for n,_ in a)
                                                and any(0 < n < k for n,_ in a)
                                                for a in groups.values()))
            counts["duplicate_children"] += int(any(bin(mask).count("1") > 1
                                                for a in groups.values() for _,mask in a))
            counts["parents_with_two_possible_changes"] += int(sum(
                sum(n >= k for n, _ in a) >= 2 for a in groups.values()) >= 2)
            require(sum(z[2] for z in answers.values()) == num,
                    (lengths, coarse, q, "number of completions"))
            bell = 1
            for items in groups.values():
                m = sum(n >= k for n, _ in items)
                bell *= len(partitions((1 << m)-1))
            require(len(answers) == bell, (lengths, coarse, q, "number of answers", bell))
            for answer, (a,b,_) in answers.items():
                est = predicted_after_answer(groups, k, answer)
                require(est == w - (b-a),
                        ("answer", lengths, g, q, coarse, answer, est, w, a, b))
            actual = w - max(b-a for a,b,_ in answers.values())
            if evaluate is not None:
                require(external.get(q, 0) == actual,
                        ("production",lengths, g, q, coarse, external.get(q, 0), actual))
            predicted = predicted_reduction(groups, k)
            require(actual == predicted,
                    ("worst", lengths, g, q, coarse, actual, predicted, answers))
            witness = adverse_answer(groups,k)
            require(witness in answers, ("unattainable", lengths,g,q,coarse,witness))
            a,b,_ = answers[witness]
            require(w - (b-a) == actual,
                    ("nonworst witness", lengths, g, q, coarse, witness, actual, answers))
            counts["guaranteed_improvement"] += int(actual > 0)


def finite_example():
    """Two distinct full blocks. The best probe at capacity 1 is not best at infinity."""
    g=5
    lengths=(5,5)
    coarse=((3,), (1,2))
    out={}
    for capacity in (None, 1):
        lo, hi, num, queries = observations(lengths,g,capacity)[coarse]
        reductions=[hi-lo-max(b-a for a,b,_ in queries[k].values()) for k in range(1,g)]
        out["unlimited" if capacity is None else "capacity_1"]=dict(
            before=[lo,hi], alternatives=num, shrink_by_k=reductions,
            best=[k+1 for k,v in enumerate(reductions) if v==max(reductions)])
    require(out["unlimited"]["shrink_by_k"] == [1,2,2,1], out)
    require(out["capacity_1"]["shrink_by_k"] == [1,0,0,0], out)
    return out


def multiparent_example():
    lengths=(10,8,7,9)
    coarse=((15,),(3,12),(1,))
    lo,hi,count,queries=observations(lengths,5)[coarse]
    def groups(column):
        return [[bit.bit_length() for bit in bits(part)] for part in column]
    def reduction(choices):
        return hi-lo-max(b-a for a,b,_ in choices.values())
    result={"lengths":list(lengths), "g":5, "observed_classes":[groups(c) for c in coarse[1:]],
            "before":[lo,hi],"fine_trees":count,
            "shrink_by_depth":[[q,reduction(answers)] for q,answers in queries.items() if q<=10],
            "answers_q7":[dict(classes=groups(key),hits=[a,b],count=n)
                          for key,(a,b,n) in sorted(queries[7].items())]}
    require((lo,hi,count,reduction(queries[7]))==(10,19,60,3),result)
    return result


def validate(evaluate=None):
    """Optional callback evaluate(events,g) -> {absolute q: worst reduction}.

    Inputs are in fine-page units (one token per fine page); absent q's are
    interpreted as zero savings. The callback receives only coarse requests.
    """
    rows=[]
    # Ordered vectors include zero-length requests and all permutations.
    for n, limit, gs in [(2,8,(2,3,4,5)),(3,6,(2,3,4)),(4,4,(2,3)),(5,3,(2,3))]:
        for g in gs:
            cnt=Counter()
            for lengths in product(range(limit+1), repeat=n):
                audit(lengths,g,cnt,evaluate)
            rows.append(dict(n=n,max_pages=limit,g=g,**cnt))
    # Additional cases allow multi-parent queries to split two or more observations.
    extra=[]
    for g, vectors in [(2,[(4,5,4,5),(3,3,4,4,2),(4,3,4,3,4)]),
                       (3,[(5,6,5,6),(6,6,6,6),(6,4,5,5,2)]),
                       (4,[(7,8,7,8),(6,7,8,8)]),
                       (5,[(10,8,7,9),(10,10,9,9)])]:
        cnt=Counter()
        for lengths in vectors:
            audit(lengths,g,cnt,evaluate)
        require(cnt["parents_with_two_possible_changes"] > 0,("inadequate coverage",g))
        extra.append(dict(vectors=vectors,g=g,**cnt))
    totals=Counter()
    for r in rows+extra:
        totals.update({k:v for k,v in r.items() if k not in ("n","g","max_pages","vectors")})
    return dict(scope="cold, serial, infinite total reusable fine pages, fixed arrival lengths",
                exhaustive=rows,selected=extra,totals=dict(totals),finite_example=finite_example(),
                multiparent=multiparent_example())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",type=Path,help="compare against an existing evidence JSON")
    ns=parser.parse_args()
    data=validate()
    if ns.check:
        expected=json.loads(ns.check.read_text(encoding="utf-8"))
        require(json.loads(json.dumps(data)) == expected,"saved evidence differs")
        print("agrees", data["totals"])
    else:
        print(json.dumps(data,sort_keys=True,indent=2))
