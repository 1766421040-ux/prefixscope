"""No network or model. Brute-force labels independently of prefix-tree search."""
from __future__ import annotations
from itertools import combinations, product, accumulate
from fractions import Fraction
from pathlib import Path
import unittest
import tempfile

from collect import ROOT, completion, counts, sha, Tape
from prefixscope import read_trace, observe
from decision import analyze, classify, gain_limits
from tiny import solve, partitions, observations, patterns, minimax, events


def sample():
    return read_trace(ROOT / "examples" / "pta.jsonl", 1).coarsen(2)


def physical_fine(paths, lengths, page):
    return observe(events(paths, lengths), page)


def signature(paths, g):
    # Pairwise lengths of common prefixes. Does not use Tape or its tree.
    def equal(u, v):
        return next((i for i, (a,b) in enumerate(zip(u,v)) if a != b), min(len(u), len(v)))
    return tuple(equal(u,v)//g for u,v in combinations(paths, 2))


class Decisions(unittest.TestCase):
    def test_four_labels_and_exact_threshold(self):
        self.assertEqual(classify([1,5], [1,4], 1), "guaranteed")
        self.assertEqual(classify([1,5], [1,4], 4), "both")
        self.assertEqual(classify([1,5], [1,4], 5), "open")
        self.assertEqual(classify([1,5], [1,4], 6), "impossible")
        self.assertEqual(classify([1,5], [5,4], 2), "open")
        with self.assertRaises(ValueError):
            classify([1,5], [0,4], 1)

    def test_reprojection(self):
        obs = sample()
        for share in (0,1):
            self.assertEqual(completion(obs, share, 1).coarsen(2), obs)

    def test_two_candidates_do_not_exclude_a_third(self):
        res = analyze(sample(), 1, [6,7], ["1/2","2/5"], ["1/17"], reference=True)
        row = res["levels"]["6"]
        self.assertEqual(row["bound_pages"], [5,9])
        self.assertEqual(row["witness_pages"], [5,8])
        self.assertEqual(row["targets"]["1/2"]["status"], "open")
        self.assertEqual(row["targets"]["2/5"]["status"], "both")
        self.assertEqual(res["levels"]["7"]["targets"]["1/2"]["status"], "both")
        self.assertEqual(res["gain"]["bound_pages"], [0,3])
        self.assertEqual(res["gain_from_totals"]["bound_pages"], [0,4])
        self.assertEqual(res["gain"]["witness_pages"], [1,1])
        self.assertEqual(res["gain"]["targets"]["1/17"]["status"], "open")

    def test_relative_order_and_paired_gains(self):
        # Two requests can each have a wide interval but the gain cannot be
        # as large as the difference between two totals on different paths.
        self.assertEqual(gain_limits(([2,0],[3,4]), ([4,0],[4,4]), 1), ([0,2],[1,2]))
        with self.assertRaises(ValueError):
            gain_limits(([0],[1]), ([0,1],[1]), 1)

    def test_physical_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"可 复核"
            result = analyze(sample(), 1, [6], ["1/2"], export=root)
            for j in (0,1):
                t = Tape.load(root/f"share-{j}.pst.gz")
                self.assertEqual(t.coarsen(2), Tape.load(root/"observed.pst.gz"))
                self.assertEqual(sum(counts(t,6,True)),result["levels"]["6"]["witness_pages"][j])
            with self.assertRaises(FileExistsError):
                analyze(sample(), 1, [6], ["1/2"], export=root)

    def test_receipts_bound_to_input_and_plan(self):
        obs = sample()
        receipt = {"observation": sha(obs.canonical_bytes()), "streams": {}}
        for i in (0,1):
            t = completion(obs,i,1)
            receipt["streams"][str(i)] = {"path": sha(t.canonical_bytes()), "6": counts(t,6,True)}
        self.assertEqual(analyze(obs,1,[6],["1/2"],receipt=receipt),
                         analyze(obs,1,[6],["1/2"]))
        for value in (True, 900, -1):
            receipt["streams"]["1"]["6"][0] = value
            with self.assertRaises(ValueError):
                analyze(obs,1,[6],["1/2"],receipt=receipt)
        receipt["observation"] = "other"
        with self.assertRaises(ValueError):
            analyze(obs,1,[6],["1/2"],receipt=receipt)

    def test_invalid_inputs(self):
        for page, caps in [(0,[6]),(3,[6]),(1,[]),(1,[3]),(1,[6,5]),(1,[6,6]),(1,[6,7,8])]:
            with self.assertRaises(ValueError):
                analyze(sample(),page,caps,["1/2"])
        with self.assertRaises(ValueError):
            analyze(sample(),1,[6],["1/2"],["1/17"])
        with self.assertRaises(ValueError):
            analyze(sample(),1,[6],["3/2"])

    def test_fully_observed_duplicate(self):
        obs = read_trace(ROOT / "examples/duplicate.jsonl",2)
        result = analyze(obs,2,[3],["1/10"])
        self.assertEqual(result["shares"], [0])
        self.assertEqual(len(result["levels"]["3"]["witness_pages"]),1)
        self.assertEqual(solve(obs,2,3,"1/10",questions=True)["queries"]["worst_case"],0)


class Exact(unittest.TestCase):
    def test_bell(self):
        for n, expected in enumerate((1,1,2,5,15,52,203)):
            self.assertEqual(len(set(partitions([(i,) for i in range(n)]))), expected)

    def test_sparse_support(self):
        r = solve(sample(),1,6,Fraction(1,2),questions=True,reference=True,show=True)
        self.assertEqual(r["patterns"],20)
        self.assertEqual(r["pattern_counts"],{"5":6,"7":8,"8":5,"9":1})
        self.assertEqual(r["possible_hit_pages"],[5,7,8,9])
        self.assertEqual(r["queries"]["worst_case"],4)
        self.assertEqual(r["queries"]["informative_tests"],5)
        self.assertEqual(r["status"],"both")
        for row in r["table"]:
            node = r["queries"]["tree"]
            while "met" not in node:
                i,j = node["requests"]
                d = node["depth_pages"]
                a,b = row["paths"][i-1][:d],row["paths"][j-1][:d]
                node = node["same" if a == b else "different"]
            self.assertEqual(node["met"], row["total"] >= 9)

    def test_no_three_questions_isolate_the_only_pass(self):
        # A pass leaf must isolate the unique passing class. Even if the
        # interviewer is told the answer, no 3-bit certificate identifies it.
        worlds = list(patterns(sample(),1))
        passed = [sum(counts(physical_fine(w,[3,3,3,4,4],1),6,True))>=9 for w in worlds]
        self.assertEqual(sum(passed),1)
        index = 1 << passed.index(True)
        masks = observations(worlds)
        for triplet in combinations(masks,3):
            keep = (1 << len(passed))-1
            for m in triplet:
                keep &= m if m & index else ~m
            self.assertGreater(keep.bit_count(),1)

    def test_exhaustive_labels(self):
        # With three requests at most three children can be needed anywhere.
        # Use the complete Cartesian product of page strings, *not* partitions.
        for lengths, b, g in [([1,2,3],1,2),([2,2,2],1,3),([5,4,3],2,2),
                               ([3,5,4],2,3),([1,1,1],2,2),([6,4,4],2,2)]:
            groups = {}
            offsets = [0, *accumulate(n//b for n in lengths)]
            for flat in product(range(3), repeat=offsets[-1]):
                ids = tuple(flat[i:j] for i,j in zip(offsets,offsets[1:]))
                key = signature(ids,g)
                if key not in groups:
                    groups[key] = (physical_fine(ids,lengths,b).coarsen(g*b), set())
                groups[key][1].add(signature(ids,1))
            for k, (obs, expected) in groups.items():
                worlds = list(patterns(obs,b))
                self.assertEqual({signature(x,1) for x in worlds}, expected)
                self.assertEqual(len(worlds),len(expected))
                for x in worlds:
                    self.assertEqual(signature(x,g),k)

    def test_bounds_and_gain_cover_all_patterns(self):
        small = sample()
        worlds = list(patterns(small,1))
        for cap in range(4,9):
            result = analyze(small,1,[cap,cap+1],["1/2"],["1/17"])
            lo, hi = result["gain"]["bound_pages"]
            for world in worlds:
                fine = physical_fine(world, [3,3,3,4,4],1)
                a,b = [sum(counts(fine,c,True)) for c in (cap,cap+1)]
                self.assertTrue(lo <= b-a <= hi)
                for c,x in ((cap,a),(cap+1,b)):
                    l,u = result["levels"][str(c)]["bound_pages"]
                    self.assertTrue(l <= x <= u)

    def test_abort_without_partial_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"out"
            with self.assertRaisesRegex(ValueError, "no exact conclusion"):
                solve(sample(),1,6,"1/2",limit=19,export=root)
            self.assertFalse(root.exists())
        with self.assertRaises(ValueError):
            minimax([((0,),)]*65,[False]*65)

    def test_certificate_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"out"
            solve(sample(),1,6,"1/2",reference=True,export=root)
            for name,truth in [("met",True),("missed",False)]:
                t = read_trace(root/f"{name}.jsonl",1)
                self.assertEqual(t.coarsen(2),sample())
                self.assertEqual(sum(counts(t,6,True))>=9, truth)

    def test_constant_and_impossible(self):
        self.assertEqual(solve(sample(),1,6,"1/4")["status"],"guaranteed")
        self.assertEqual(solve(sample(),1,6,"10/17")["status"],"impossible")
        self.assertEqual(solve(sample(),1,6,"1",questions=True)["queries"]["worst_case"],0)


class Gap(unittest.TestCase):
    def test_aging_and_fixed_children(self):
        from gap import gap_tape
        # g=2. Assigning a fresh, different complete child at time 6 reuses
        # the first fine page visited at t=0. Repeated visible keys do not move.
        visible = observe([dict(input_length=2,hash_ids=[x]) for x in [7,8,9,10,7,8]],2)
        t, tally = gap_tape(visible,1,[4,8])
        words = [e["hash_ids"] for e in t.symbols()]
        self.assertEqual(words[0],words[4])
        self.assertEqual(words[1],words[5])
        self.assertNotEqual(words[0],words[3])
        self.assertEqual(words[0][0],words[3][0])
        self.assertNotEqual(words[1][0],words[3][0])
        self.assertEqual(tally,{"fresh":3,"reuse_after_gap":1,"known":2})

    def test_clock_agrees_with_slow_uncompressed_generator(self):
        import random
        from gap import gap_tape
        rng = random.Random(24003)
        for page,g in [(1,2),(2,3),(3,4),(2,2)]:
            block = page*g
            for repeat in range(21):
                lengths = [rng.randint(1,8*page) for _ in range(28)]
                coarse = [tuple(rng.randrange(4) for _ in range(n//block)) for n in lengths]
                obs = observe(events(coarse,lengths), block)
                caps = [8,15]
                t,_ = gap_tape(obs,page,caps)
                # Use path tuples, a linear scan of past uses and explicit
                # per-page symbols instead of compact LCPs and global IDs.
                clock, seq, chosen, last, full = 0, 0, {}, {}, []
                for n,blocks in zip(lengths,coarse):
                    ids = []
                    for j in range(len(blocks)+bool(n//page % g)):
                        parent = blocks[:j]
                        child = blocks[:j+1] if j<len(blocks) else None
                        if child is not None and child in chosen:
                            tag = chosen[child]
                        else:
                            maybe = [(stamp,key) for (pre,key),stamp in last.items()
                                     if pre==parent and 12<=clock-stamp<=15]
                            if maybe:
                                tag = min(maybe)[1]
                            else:
                                seq += 1
                                tag = seq
                            if child is not None:
                                chosen[child] = tag
                        last[parent,tag] = clock
                        ids.extend([tag] * min(g-1,n//page-len(ids)))
                        if child is not None:
                            ids.append(child[-1])
                    full.append(ids)
                    clock += (n+page-1)//page
                target = physical_fine(full, lengths, page)
                self.assertEqual(target.coarsen(page), t.coarsen(page))
                for c in caps:
                    self.assertEqual(counts(t,c,False),counts(target,c,True))

    def test_gap_preconditions(self):
        from gap import gap_tape
        with self.assertRaises(ValueError):
            gap_tape(sample(),1,[6])
        with self.assertRaises(ValueError):
            gap_tape(sample(),2,[6,7])


if __name__ == "__main__":
    unittest.main()
