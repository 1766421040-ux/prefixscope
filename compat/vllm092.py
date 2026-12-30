"""Cold, one-group vLLM 0.9.2 prefix metadata replay on a CPU.

No model, scheduler, hash generation for full pages, or external dependencies.
The caller supplies global *whole-prefix identities*, not local block labels.
"""
from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace

from .verify_sources import verify

verify()
from ._core import BlockHash, FullAttentionSpec, KVCacheManager


def _manager(capacity: int, page: int) -> KVCacheManager:
    group = SimpleNamespace(kv_cache_spec=FullAttentionSpec(page))
    # BlockPool reserves physical block zero. capacity excludes that null block.
    config = SimpleNamespace(num_blocks=capacity+1, kv_cache_groups=[group])
    return KVCacheManager(config, max_model_len=capacity*page, enable_caching=True,
                          use_eagle=False, log_stats=False, enable_kv_cache_events=False)


def _step(manager: KVCacheManager, index: int, length: int, ids: tuple[int, ...]) -> int:
    page = manager.block_size
    if type(length) is not int or not 0 < length <= manager.max_model_len:
        raise ValueError(f"request {index}: length must be positive and fit in the physical pool")
    if len(ids) != length // page:
        raise ValueError(f"request {index}: expected one prefix ID per complete page")
    if any(type(x) is not int or x <= 0 for x in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"request {index}: IDs must be distinct positive integers on each path")
    rid = str(index)
    req = SimpleNamespace(request_id=rid, num_tokens=length, num_computed_tokens=0,
                          sampling_params=None)
    # Full identities are provided by the caller. Keeping token_ids empty leaves
    # only the supplied global identity and group 0 in an equality comparison.
    manager.req_to_block_hashes[rid] = [BlockHash(x, ()) for x in ids]
    if length < page:
        # The upstream empty-list branch calls hash_request_tokens. Only the
        # length of this short slice is read, so no actual hash is generated.
        req.all_token_ids = range(length)
        req.mm_positions, req.lora_request, req.cache_salt = (), None, None
    computed, tokens = manager.get_computed_blocks(req)
    allocated = manager.allocate_slots(req, num_new_tokens=length-tokens,
                                       num_new_computed_tokens=tokens,
                                       new_computed_blocks=computed)
    if allocated is None:
        raise RuntimeError(f"request {index}: unexpected allocation failure")
    manager.free(req)
    manager.free_block_hashes(req)
    if manager.block_pool.get_num_free_blocks() != manager.kv_cache_config.num_blocks-1:
        raise RuntimeError(f"request {index}: physical block leaked across requests")
    return tokens // page


def replay(paths: Iterable[tuple[int, tuple[int, ...]]], capacity: int,
           page: int = 16) -> list[int]:
    """Return one count of hit pages per request, in stream order.

    Each (token_count, prefix_ids) uses globally unique IDs for whole prefixes.
    The same prefix on different requests must get the same ID. Cross-request
    identity consistency is a caller precondition, not a retained registry.
    capacity counts usable physical pages. Even a partial tail needs one slot.
    """
    if type(capacity) is not int or capacity < 1 or type(page) is not int or page < 1:
        raise ValueError("capacity and page must be positive integers")
    manager = _manager(capacity, page)
    return [_step(manager, i, n, ids) for i, (n, ids) in enumerate(paths)]
