"""Small physical-page fixtures for the one-pass CPU reference."""
from __future__ import annotations

import hashlib
from unittest import TestCase
from unittest.mock import patch

from . import _core
from .verify_sources import BASE, SOURCES, verify
from .vllm092 import _manager, _step, replay


class SourceIntegrity(TestCase):
    def test_subset_is_the_exact_source_selection(self):
        verify()
        self.assertEqual(sum(len(names) for _, _, names in SOURCES), 15)
        self.assertEqual(hashlib.sha256((BASE / "LICENSE").read_bytes()).hexdigest(),
                         "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4")

    def test_changed_source_rejected_before_parsing(self):
        original = type(BASE).read_bytes
        for name, reason in [("kv_cache_utils.py.txt", "digest mismatch"),
                             ("_core.py", "selected definitions")]:
            def changed(path):
                return b"corrupt" if path.name == name else original(path)
            with self.subTest(name=name), patch.object(type(BASE), "read_bytes", changed), \
                    self.assertRaisesRegex(ValueError, reason):
                verify()

    def test_upstream_classes_and_null_reservation(self):
        manager = _manager(2, 16)
        self.assertIs(type(manager), _core.KVCacheManager)
        self.assertIs(type(manager.coordinator), _core.UnitaryKVCacheCoordinator)
        self.assertIs(type(manager.coordinator.single_type_managers[0]), _core.FullAttentionManager)
        pool = manager.block_pool
        self.assertIs(type(pool), _core.BlockPool)
        self.assertIs(type(pool.free_block_queue), _core.FreeKVCacheBlockQueue)
        self.assertEqual(len(pool.blocks), 3)
        self.assertTrue(pool.null_block.is_null)
        self.assertEqual(pool.null_block.block_id, 0)
        self.assertEqual(pool.get_num_free_blocks(), 2)


class PhysicalReplay(TestCase):
    def test_empty_stream_and_nonempty_prompt(self):
        self.assertEqual(replay(iter(()), 2), [])
        self.assertEqual(replay(iter([(1,()), (15,()), (16,(1,)), (16,(1,))]), 1),
                         [0,0,0,0])

    def test_length_minus_one_and_cold_restarts(self):
        rows = [(32,(1,2)), (32,(1,2)), (33,(1,2)), (17,(1,)), (18,(1,))]
        for _ in range(2):
            self.assertEqual(replay(iter(rows), 3), [0,1,2,1,1])
        self.assertEqual(replay([(2,(1,2)), (2,(1,2))], 2, page=1), [0,1])

    def test_noncacheable_tail_consumes_a_slot(self):
        # The extra short request displaces A despite publishing no complete page.
        a, tail, read = (16,(1,)), (1,()), (17,(1,))
        self.assertEqual(replay([a, tail, read], 2), [0,0,1])
        self.assertEqual(replay([a, tail, tail, read], 2), [0,0,0,0])

    def test_deepest_page_is_first_eviction_candidate(self):
        self.assertEqual(replay([(32,(1,2)), (16,(3,)), (17,(1,))], 2), [0,0,1])

    def test_aligned_recomputation_keeps_physical_duplicates(self):
        a, b, read = (16,(1,)), (16,(2,)), (17,(1,))
        self.assertEqual(replay([a,b,read], 2), [0,0,1])
        self.assertEqual(replay([a,b,b,read], 2), [0,0,0,0])

    def test_first_matching_copy_and_post_release_queue(self):
        manager = _manager(3,16)
        for i,n in enumerate((16,16,17)):
            self.assertEqual(_step(manager, i, n, (35_000_000,)), int(i == 2))
        pool = manager.block_pool
        self.assertEqual(len(pool.cached_block_hash_to_block), 1)
        self.assertEqual(list(next(iter(pool.cached_block_hash_to_block.values()))), [1,2])
        queue = pool.free_block_queue.get_all_free_blocks()
        self.assertEqual([b.block_id for b in queue], [2,3,1])
        self.assertTrue(all(b.ref_cnt == 0 for b in queue))
        self.assertIsNone(queue[1].block_hash)
        self.assertFalse(manager.req_to_block_hashes)

    def test_malformed_rows_and_insufficient_pool(self):
        for row in [(0,()), (-1,()), (17,(1,2)), (16,()), (32,(1,1)),
                    (16,(True,)), (16,(0,)), (16,(-4,)), (True,()), (33,(1,2))]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                replay([row], 2)
        for capacity, page in [(0,16), (1,0), (True,16), (1,1.0)]:
            with self.subTest(capacity=capacity,page=page), self.assertRaises(ValueError):
                replay([], capacity, page)
