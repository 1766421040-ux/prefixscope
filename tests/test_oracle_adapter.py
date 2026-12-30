"""Black-box differential tests, suitable for unittest discovery in tests/."""
import random
import unittest

from prefixscope import (dominates, envelope, expansion, gain_bounds, hit_pages,
                         observe, ranks)

if __package__:
    from . import oracle
else:
    import oracle


def tape_from(obs,g):
    return observe([{"input_length":n, "hash_ids":list(ids)} for n,ids in obs],g)


def evaluate(obs,g):
    """The optimized replay receives just the coarse observation."""
    tape = tape_from(obs,g)
    last = sum(n for n,_ in obs)
    bounds = envelope(tape,1) if last else None
    result = []
    for share in (0,g-1):
        fine = tape.resolve(1,share)
        paths = [row["hash_ids"] for row in fine.symbols()]
        if oracle.observe(paths,g) != obs:
            raise AssertionError(("impossible witness", obs, g, paths))
        matrix = tuple(tuple(hit_pages(intervals,c) for c in range(last+1))
                      for intervals in ranks(fine))
        if matrix != oracle.matrix(paths):
            raise AssertionError(("bad witness replay", obs, g, paths))
        if bounds:
            curve = (bounds.low,bounds.high)[len(result)]
            totals = list(map(sum,zip(*matrix)))
            if [curve.at(c) for c in range(last+1)] != totals:
                raise AssertionError(("curve mismatch", obs, g, totals))
            for need in range(last+2):
                first = next((c for c,count in enumerate(totals) if count >= need),None)
                if first != curve.first(need):
                    raise AssertionError(("minimum capacity mismatch", obs, g, need))
        result.append(matrix)
    return tuple(result)


def _gain_evaluator():
    last = None
    row_pairs = ()

    def interval(obs,g,a,b):
        nonlocal last, row_pairs
        if last != (obs,g):
            tape = tape_from(obs,g)
            row_pairs = tuple(zip(ranks(tape.resolve(1,0)), ranks(tape.resolve(1,g-1))))
            last = (obs,g)
        pairs = [gain_bounds(lo,hi,a,b) for lo,hi in row_pairs]
        return tuple(map(sum,zip(*pairs)))
    return interval


class ExactReplay(unittest.TestCase):
    def test_all_three_request_inputs(self):
        for g in (1,2,3,4):
            with self.subTest(g=g):
                oracle.validate(evaluate, n=3, max_depth=4, g=g)

    def test_all_four_request_inputs(self):
        for g in (2,3):
            with self.subTest(g=g):
                oracle.validate(evaluate,n=4,max_depth=3,g=g)

    def test_expansion_outer_bounds(self):
        for n,d,g in ((3,4,2),(3,4,3),(3,4,4),(4,3,2),(4,3,3)):
            with self.subTest(n=n,d=d,g=g):
                stats = oracle.validate_gains(_gain_evaluator(),n=n,max_depth=d,g=g)
                self.assertGreater(stats["slack_low"],0)
                self.assertGreater(stats["slack_high"],0)

    def test_expansion_is_not_claimed_to_be_sharp(self):
        # Different complete groups A,B or A,B,A. There are just two
        # topologies in each case: AB share their first page or they do not.
        for obs,b,expected,exact in (
            (((2,(0,)),(2,(1,))),2,[0,1],0),
            (((2,(0,)),(2,(1,)),(2,(0,))),3,[0,3],1),
            (((2,(0,)),(1,()),(2,(0,))),2,[0,2],1),
        ):
            info = expansion(tape_from(obs,2),1,1,b)
            self.assertEqual(info["extra_hit_tokens_outer"],expected)
            feasible = [p for p in oracle.fine_traces(n for n,_ in obs)
                        if oracle.observe(p,2) == obs]
            self.assertEqual(len(feasible),2)
            self.assertEqual({sum(oracle.replay(p,b))-sum(oracle.replay(p,1))
                              for p in feasible},{exact})

    def test_tails_ties_local_labels_and_nonintegral_token_lengths(self):
        rng = random.Random(326101)
        for g in (1,2,3,8,32):
            for _ in range(12):
                original = []
                for i in range(15):
                    parent = rng.choice(original)["hash_ids"] if original else []
                    # Local child symbols can occur below different parents.
                    labels = parent[:rng.randrange(len(parent)+1)]
                    labels += [rng.randrange(4) for _ in range(rng.randrange(8))]
                    n = len(labels)*16 + rng.randrange(16)
                    # Presence of an extra, uncacheable label is optional.
                    if n%16 and rng.random()<0.5:
                        labels.append(80+i)
                    original.append({"timestamp":rng.randrange(5),
                                     "input_length":n,"hash_ids":labels})
                seq = sorted(original,key=lambda r:r["timestamp"])
                paths = tuple(tuple(r["hash_ids"][:r["input_length"]//16]) for r in seq)
                tape = observe(original,16)
                coarse = tape.coarsen(16*g)
                self.assertEqual(oracle.observe(paths,g),oracle.observe(
                    [r["hash_ids"] for r in coarse.resolve(16,0).symbols()],g))
                for reserve in (False, True):
                    reference = tuple(ranks(tape,reserve_last=reserve))
                    lows = tuple(ranks(coarse.resolve(16,0),reserve_last=reserve))
                    highs = tuple(ranks(coarse.resolve(16,g-1),reserve_last=reserve))
                    for lo,v,hi in zip(lows,reference,highs):
                        self.assertTrue(dominates(v,lo))
                        self.assertTrue(dominates(hi,v))
                    for c in (0,1,2,4,7,11,16,100):
                        real = oracle.replay(paths,c)
                        if reserve:
                            real = tuple(min(h,max(0,(r["input_length"]-1)//16))
                                         for h,r in zip(real,seq))
                        self.assertEqual(tuple(hit_pages(v,c) for v in reference),real)


if __name__ == "__main__":
    unittest.main()
