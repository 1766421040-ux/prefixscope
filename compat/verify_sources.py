"""Check fixed upstream files and the static subset imported by vllm092.

No path arguments, dynamic imports, exec, or eval. Only allowlisted top-level
definitions are copied. The upstream files are data, never Python modules.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

BASE = Path(__file__).resolve().parent
COMMIT = "a5dd03c1ebc5e4f56f3c9d3dc0436e9c582c978f"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
# Name, pinned SHA-256, exact selection in upstream order.
SOURCES = (
    ("kv_cache_utils", "ab20eb7d03a6a24cd3b10dce891d04a2efe5d452de4369a09d1c9f6df0dc8bf0",
     ("BlockHash", "BlockHashWithGroupId", "KVCacheBlock", "FreeKVCacheBlockQueue",
      "need_extra_keys", "hash_request_tokens")),
    ("block_pool", "845535af8ab6db466b0277bde183ce06de1f6c607e51136381e33b0423b49175",
     ("BlockPool",)),
    ("single_type_kv_cache_manager", "e8628bfcd3bafd2a309ebb442ba74321cb443b6f8b1e09eac4d857254a549e41",
     ("SingleTypeKVCacheManager", "FullAttentionManager", "get_manager_for_kv_cache_spec")),
    ("kv_cache_coordinator", "5ba85afa4d61977960de47ecb3d1cfc6f8063c7e1bd421f69c28ca40318477a3",
     ("KVCacheCoordinator", "UnitaryKVCacheCoordinator", "get_kv_cache_coordinator")),
    ("kv_cache_manager", "5448a5d5953ae82affff65673474b6c7697b542eb2cb5de2f9288e1fc2edb979",
     ("KVCacheBlocks", "KVCacheManager")),
)

HEADER = '''# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Modified distribution of vLLM 0.9.2 for one-group metadata replay.

Definitions below are copied verbatim from the pinned vllm/v1/core files.
Only the imports, annotation evaluation and surrounding configuration have
been adapted. See verify_sources.py for the exact extraction and README.md
for the limited call path. This file is not a general vLLM implementation.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Optional


@dataclass(frozen=True)
class FullAttentionSpec:
    block_size: int


def cdiv(n, d):
    return (n + d - 1) // d
'''

FOOTER = '''
# Local adapter: only the supported single full-attention group can be created.
spec_manager_map = {FullAttentionSpec: FullAttentionManager}
'''


def _checked(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"vLLM 0.9.2 source digest mismatch: {path.name}")
    return data


def expected_source() -> bytes:
    """Reconstruct the deterministic subset as bytes without executing it."""
    _checked(BASE / "LICENSE", LICENSE_SHA256)
    parts = [HEADER]
    for name, digest, selected in SOURCES:
        path = BASE / "upstream" / f"{name}.py.txt"
        raw = _checked(path, digest)
        lines = raw.decode("utf-8").splitlines(keepends=True)
        nodes = [n for n in ast.parse(raw, filename=str(path)).body
                 if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in selected]
        if tuple(n.name for n in nodes) != selected:
            raise ValueError(f"unexpected definition set in {path.name}")
        parts.append(f"\n\n# vllm/v1/core/{name}.py\n")
        for node in nodes:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            parts.append("\n\n" + "".join(lines[start-1:node.end_lineno]))
    parts.append(FOOTER)
    return "".join(parts).encode("utf-8")


def verify() -> None:
    if expected_source() != (BASE / "_core.py").read_bytes():
        raise ValueError("vLLM 0.9.2 selected definitions or adapters changed")


if __name__ == "__main__":
    verify()
    print("verified vLLM", COMMIT, len(SOURCES), "source files and LICENSE")
