"""Linear-size radix layout from a stream of adjacent visible LCPs.

No token, original path-ID or order of sibling labels is retained. A branch
can be represented even when no terminal is exactly at its depth.
"""
from __future__ import annotations


def hierarchy(rows, height):
    """Build at most two nodes per request. Heights and LCPs use the same unit."""
    parent = [-1]
    depth = [0]
    cursor = [0]
    terminals = [0] * len(rows)
    for row in rows:
        shared = row.common
        prev = 0
        while depth[cursor[-1]] > shared:
            prev = cursor.pop()
        if depth[cursor[-1]] < shared:
            # The new branch splits the edge above the previous child.
            parent.append(cursor[-1])
            parent[prev] = len(depth)
            cursor.append(len(depth))
            depth.append(shared)
        end = height(row.tokens)
        if end > shared:
            parent.append(cursor[-1])
            cursor.append(len(depth))
            depth.append(end)
        terminals[row.order] = cursor[-1]
    return parent, depth, terminals


def canonical(rows, height):
    """Visit siblings by first arrival, hidden tails by length then arrival.

    Rounding a fine LCP down can cause an earlier long row to precede a
    short tail at the same visible node. Restore prefix-first order here.
    """
    parent, depth, terminals = hierarchy(rows, height)
    lengths = [0] * len(rows)
    for row in rows:
        lengths[row.order] = row.tokens
    children, ended = {}, {}
    visited = bytearray(len(parent))
    visited[0] = 1
    for order, leaf in enumerate(terminals):
        ended.setdefault(leaf, []).append((lengths[order], order))
        node = leaf
        while not visited[node]:
            visited[node] = 1
            children.setdefault(parent[node], []).append(node)
            node = parent[node]
    todo = [(0, 0)]
    while todo:
        node, shared = todo.pop()
        if node in ended:
            for tokens, order in sorted(ended[node]):
                yield order, tokens, shared
                shared = depth[node]
        if node in children:
            for i in range(len(children[node])-1, -1, -1):
                todo.append((children[node][i], depth[node] if i else shared))
