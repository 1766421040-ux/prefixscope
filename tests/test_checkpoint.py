import json
from pathlib import Path
import random
import tempfile
import unittest

from prefixscope import observe, ranks, envelope, dominates
from prefixscope.checkpoint import (answered, simulate, profile, recommend, refined_envelope)
from tools import evaluate

if __package__:
    from . import probe_oracle as brute
else:
    import probe_oracle as brute


def coarse_requests(paths, page, g, q):
    labels, extra = {}, {}
    rows = []
    for i, p in enumerate(paths):
        ids = [labels.setdefault(p[:j], len(labels)) for j in range(g, len(p)+1, g)]
        row = {"timestamp": i, "hash_ids": ids, "input_length": page*len(p) + i % page}
        if len(p) >= q:
            row["checkpoint_id"] = extra.setdefault(p[:q], len(extra))
        rows.append(row)
    return rows


class Masking(unittest.TestCase):
    def test_file_reveals_no_order_of_hidden_siblings(self):
        def of(paths):
            return observe([{"input_length": len(p), "hash_ids": list(p)} for p in paths], 1)
        a = of([(0,0), (0,1), (1,0)])
        b = of([(0,0), (1,0), (0,1)])
        self.assertNotEqual(a, b)
        self.assertEqual(a.coarsen(2).canonical_bytes(), b.coarsen(2).canonical_bytes())
        self.assertEqual(of([(3,3),(2,1),(3,7)]), b)

    def test_changed_input_same_total_is_rejected_even_without_truth(self):
        for name, width in (("thinking",16), ("conversation",512)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                def put(ns):
                    t = observe([{"input_length": n, "hash_ids": [i]*(n//width)}
                                 for i,n in enumerate(ns)],width)
                    t.export(d/(name+".pst.gz"))
                put((48,16))
                evaluate.mask(d, d, name)
                keys = []
                for b in evaluate.SIZES if name=="thinking" else (512,):
                    key = name+"-"+str(b)
                    evaluate.lock_predictions(d, d, key)
                    keys.append(key)
                evaluate.seal(d, keys)
                self.assertEqual(len(list(evaluate.grade(d,d,name))), len(keys))
                put((32,32))
                with self.assertRaisesRegex(ValueError, "input mismatch"):
                    list(evaluate.grade(d,d,name))


class Checkpoint(unittest.TestCase):
    def test_small_complete_enumeration(self):
        def run(events, g):
            t = observe(events, g)
            summary = profile(t, 1)
            result = {q:summary.reduction(q) for q in range(1,max(r["input_length"] for r in events)+1)}
            best = max(result.values(), default=0)
            choice = next((q for q in result if result[q] == best and best), None)
            self.assertEqual(summary.choose(), (choice,best))
            if t.tokens:
                e = envelope(t, 1)
                self.assertEqual(summary.width, e.high.counts[-1]-e.low.counts[-1])
            return result
        evidence = brute.validate(run)
        path = Path(__file__).with_name("probe_evidence.json")
        self.assertEqual(json.loads(json.dumps(evidence)), json.loads(path.read_text("utf-8")))

    def test_checkpoints_recreate_all_answers_on_tiny_trees(self):
        for lengths, g in [((2,2,1),2),((5,4,6),3),((4,4,3,3),2),((2,4,2,6),4)]:
            for coarse,(lo,hi,_,queries) in brute.observations(lengths,g).items():
                for q,answers in queries.items():
                    for answer,(a,b,_) in answers.items():
                        events = brute.as_requests(lengths,coarse,g)
                        for idx, r in enumerate(events):
                            if r["input_length"] >= q:
                                r["checkpoint_id"] = next(m for m in answer if m & (1<<idx))
                        refined = refined_envelope(*answered(events,g,1,q))
                        self.assertEqual((refined.low.counts[-1],refined.high.counts[-1]),(a,b))

    def test_invalid_answer(self):
        def row(n, ids, k):
            return {"input_length":n,"hash_ids":ids,"checkpoint_id":k}
        for q,events in [(1,[row(0,[],1)]),(1,[row(2,[1],1),row(2,[1],2)]),
                         (3,[row(4,[1,3],9),row(3,[2],9)]),(2,[row(4,[1,2],3)]),
                         (1,[row(2,[0],True)]),(1,[row(2,[0],1<<64)]),
                         (1,[{"input_length":3,"hash_ids":[1]}])]:
            with self.subTest(q=q,events=events),self.assertRaises(ValueError):
                answered(events,2,1,q)

    def test_no_extra_needed(self):
        t = observe([{"input_length":64,"hash_ids":[12]}]*5,64)
        self.assertIsNone(recommend(t,16)["checkpoint_tokens"])
        self.assertEqual(recommend(t,16)["original_width_tokens"],0)

    def test_huge_gap_is_not_expanded(self):
        g = 10**12
        t = observe([{"input_length":g,"hash_ids":[i]} for i in (1,2)],g)
        self.assertEqual(profile(t,1).choose(), (g//2,g//2))

    def test_arrival_tail_and_multiple_depths(self):
        rng = random.Random(9)
        for _ in range(120):
            page = rng.randrange(1,6)
            g = rng.randrange(2,8)
            q = rng.randrange(4)*g+rng.randrange(1,g)
            paths = []
            for i in range(18):
                base = rng.choice(paths) if i else ()
                path = base[:rng.randrange(len(base)+1)] + tuple(rng.randrange(3) for j in range(rng.randrange(15)))
                paths.append(path)
            events = coarse_requests(paths,page,g,q)
            src = observe([dict(e, hash_ids=list(path)) for e,path in zip(events,paths)],page)
            got = answered(events[::-1],page*g,page,q)
            self.assertEqual(got,simulate(src,page*g,q))
            for a,t,b in zip(ranks(got[0]),ranks(src),ranks(got[1])):
                self.assertTrue(dominates(t,a) and dominates(b,t))


if __name__ == "__main__":
    unittest.main()
