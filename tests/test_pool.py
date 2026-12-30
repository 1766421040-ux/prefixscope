from pathlib import Path
from random import Random
import subprocess
import sys
import unittest
import json

from prefixscope import observe, envelope, hit_pages, pool_bounds, read_trace
from prefixscope.pool import slot_ranks
from prefixscope.physical import replay as physical
from tools.pool_compare import stream, toy

ROOT = Path(__file__).resolve().parents[1]


def rows(keys, last, depth=2):
    return [dict(input_length=len(path)*depth+tail,hash_ids=list(path))
            for path,tail in zip(keys,last)]


def simple_counts(paths, capacity, page):
    """Independent list of physical instances, with an increasing allocation clock."""
    stack = []
    stamp = 0
    for length, path in paths:
        full = list(path)
        if length % page:
            full.append(None)
        hits = []
        for ident in full[:-1]:
            matches = [entry for entry in stack if entry[1] == ident]
            if not matches:
                break
            selected = min(matches)
            hits.append(selected)
            stack.remove(selected)
        yield len(hits)
        batch = hits[:]
        for ident in full[len(hits):]:
            stamp += 1
            batch.append((stamp,ident))
        stack = (batch+stack)[:capacity]


class Physical(unittest.TestCase):
    def test_known_paths_can_have_nonsharp_bounds(self):
        t = read_trace(ROOT/"examples/duplicate.jsonl",2)
        ans = pool_bounds(t,2)
        self.assertEqual(ans.minimum_slots,3)
        self.assertEqual(ans.decision(3,"1/5")["status"],"unresolved")
        self.assertEqual(ans.decision(3,"1/5")["hits_pages"],[0,2])
        self.assertEqual(list(simple_counts(stream(t),3,2)),[0,0,0,0,1])
        self.assertEqual(list(simple_counts(toy(),3,2)),[0,0,0,0,1])
        self.assertEqual(ans.decision(3,"1/3")["status"],"impossible")

    def test_partial_tail_competes_even_when_unreadable(self):
        t = observe(rows([[1],[2],[1]],[1,1,1]),2)
        self.assertEqual(envelope(t,2,reserve_last=True).low.at(2),1)
        self.assertEqual(list(simple_counts(stream(t),2,2)),[0,0,0])
        self.assertEqual(pool_bounds(t,2).decision(2,"1/9")["hits_pages"],[0,0])
        self.assertEqual(pool_bounds(t,2).decision(4,"1/9")["hits_pages"],[1,1])

    def test_capacity_assumptions(self):
        t = observe(rows([[1,2]],[1]),2)
        with self.assertRaisesRegex(ValueError,"needs 3"):
            pool_bounds(t,2).decision(2,"0")
        with self.assertRaisesRegex(ValueError,"nonempty"):
            pool_bounds(observe(rows([[],[1]],[0,1]),2),2)
        with self.assertRaises(ValueError):
            pool_bounds(t,3)

    def test_whole_prefix_ids(self):
        r = rows([[3,2], [3,2,1], [4,2], [], [3,2,1], [4,2,1]], [1,0,0,1,1,0])
        events = list(stream(observe(r,2)))
        seen, back = {},{}
        for (n, ids), expected in zip(events, r):
            self.assertEqual(n,expected["input_length"])
            self.assertEqual(len(ids), n//2)
            for i, x in enumerate(ids,1):
                key = tuple(expected["hash_ids"][:i])
                self.assertEqual(seen.setdefault(key,x),x)
                self.assertEqual(back.setdefault(x,key),key)

    def test_random_physical_slots_across_capacities(self):
        rng=Random(538921)
        for trial in range(90):
            data = []
            for _ in range(27):
                n = rng.randint(1,10)
                data.append(dict(input_length=n,hash_ids=[rng.randrange(2) for _ in range(n//2)]))
            tape = observe(data,2)
            truth = {c:list(simple_counts(stream(tape),c,2)) for c in (5,6,11,19)}
            for width in (2,4,6):
                coarse=tape.coarsen(width)
                low=list(slot_ranks(coarse,2,lower=True))
                high=list(slot_ranks(coarse,2,lower=False))
                for c,series in truth.items():
                    for i,val in enumerate(series):
                        self.assertLessEqual(hit_pages(low[i],c),val)
                        self.assertGreaterEqual(hit_pages(high[i],c),val)

    def test_pool_mode_is_separate(self):
        data = json.loads(subprocess.check_output([sys.executable,"-B","-m","prefixscope",
                "pool","examples/duplicate.jsonl","--block","2","--page","2","--capacity","3",
                "--goal","1/5"],cwd=ROOT))
        self.assertIs(data["sharp"],False)
        self.assertNotIn("min_capacity_possible",data["decision"])

    def test_vllm_metadata_small_inputs(self):
        from compat.vllm092 import replay
        self.assertEqual(replay(toy(),3,2),[0,0,0,0,1])
        rng = Random(98673)
        data=[]
        for _ in range(1000):
            n=rng.randint(1,12)
            data.append(dict(input_length=n,hash_ids=[rng.randrange(3) for _ in range(n//2)]))
        tape=observe(data,2)
        for c in (6,7,10,16):
            self.assertEqual(replay(stream(tape),c,2),list(simple_counts(stream(tape),c,2)))
            self.assertEqual(replay(stream(tape),c,2),list(physical(tape,2,c)))

    def test_late_split_physical_replay_is_not_an_upper_bound(self):
        from compat.vllm092 import replay
        ranked = []
        for head in ("PTA","PTB"):
            strings = (head,"PSZ","PTB","PTBX","PSZX")
            t=observe([dict(input_length=len(word), hash_ids=list(map(ord,word)))
                       for word in strings],1)
            hits = replay(stream(t),6,1)
            self.assertEqual(hits,list(physical(t,1,6)))
            ranked.append((t.coarsen(2),hits))
        self.assertEqual(ranked[0][0],ranked[1][0])
        self.assertEqual(ranked[0][1],[0,1,2,3,3])
        self.assertEqual(ranked[1][1],[0,1,2,3,2])
        coarse = ranked[0][0]
        self.assertEqual(list(physical(coarse.resolve(1,1),1,6)),ranked[1][1])
        self.assertEqual(pool_bounds(coarse,1).decision(6,"1/2")["hits_pages"],[5,9])
        with self.assertRaisesRegex(ValueError,"resolution"):
            list(physical(coarse,1,6))
