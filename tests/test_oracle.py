"""The oracle itself can be checked without the production implementation."""
import itertools
from fractions import Fraction
import random
import unittest

if __package__:
    from . import oracle
else:
    import oracle


def total(trace, capacity):
    return sum(oracle.replay(trace, capacity))


class Semantics(unittest.TestCase):
    def test_siblings_renamed_under_each_parent(self):
        # The third request can reuse the 2-root, never the 1→7 suffix alone.
        seq = ((1,7), (2,), (2,7), (2,8), (2,7))
        self.assertEqual(oracle.observe(seq, 1),
                         ((2,(0,0)), (1,(1,)), (2,(1,0)), (2,(1,1)), (2,(1,0))))
        self.assertEqual(oracle.replay(seq, 5), (0,0,1,1,2))

    def test_only_full_groups_present(self):
        self.assertEqual(oracle.observe([(0,), (1,2), (1,2,3), (2,3,4)], 2),
                         ((1,()), (2,(0,)), (3,(0,)), (3,(1,))))

    def test_empty_requests_and_capacity(self):
        self.assertEqual(oracle.matrix(()), ())
        self.assertEqual(oracle.matrix(((), ())), ((0,), (0,)))
        self.assertEqual(oracle.replay(((0,1), (), (0,), (0,1)), 0), (0,0,0,0))
        self.assertEqual(oracle.replay(((0,1), (), (0,), (0,1)), 2), (0,0,1,2))

    def test_old_state_then_shallow_first(self):
        # A deep-first release would keep (5,4) as the sole key, missing 5.
        self.assertEqual(oracle.replay(((5,4), (5,1)), 1), (0,1))
        self.assertEqual(oracle.replay(((5,4), (5,4)), 1), (0,1))
        # Touching only the misses, rather than the old path as well, loses A.
        self.assertEqual(oracle.replay(((0,), (1,), (0,), (2,), (0,)), 2), (0,0,1,0,1))

    def test_prefix_closed_cache_with_many_branches(self):
        rng = random.Random(24791)
        for _ in range(50):
            paths = tuple(tuple(rng.randrange(3) for _ in range(rng.randrange(9)))
                          for _ in range(rng.randrange(3,13)))
            for c in (0,1,2,3,7,11,13,99):
                self.assertEqual(oracle.replay(paths, c), oracle.history_replay(paths, c))

    def test_integer_domain(self):
        for number in (-1, False, 1.5, "1"):
            with self.assertRaises(ValueError):
                oracle.replay([(0,)], number)
            with self.assertRaises(ValueError):
                oracle.observe([(number,)], 2)
        with self.assertRaises(ValueError):
            oracle.observe([],0)
        with self.assertRaises(ValueError):
            list(oracle.fine_traces((1,-1)))


class Exhaustion(unittest.TestCase):
    def test_canonical_enumerator_covers_every_raw_labelling(self):
        # Each of up to three requests uses a distinct symbol if necessary.
        paths = [p for d in range(3) for p in itertools.product(range(3), repeat=d)]
        brute = {}
        for raw in itertools.product(paths, repeat=3):
            canon = tuple(row for _,row in oracle.observe(raw, 1))
            self.assertEqual(oracle.replay(raw, 2), oracle.replay(canon, 2))
            brute.setdefault(tuple(map(len,raw)),set()).add(canon)
        for lengths, expected in brute.items():
            cases = list(oracle.fine_traces(lengths))
            self.assertEqual(set(cases), expected)
            self.assertEqual(len(cases), len(expected))

    def test_all_g2_components(self):
        result = oracle.validate(g=2)
        self.assertEqual((result["fine_classes"], result["observations"],
                          result["nontrivial_bands"], result["request_capacity_cells"]),
                         (894,312,270,7938))

    def test_same_granularity_gives_zero_width(self):
        for obs,band in oracle.iter_groups(n=3, max_depth=3, g=1):
            direct = oracle.matrix([p for _,p in obs])
            self.assertEqual((band.low,band.high,band.cardinality), (direct,direct,1))

    def test_detect_missing_hidden_sharing(self):
        def never_reuse(obs, g):
            zeros = [[0]*(1+sum(n for n,_ in obs)) for _ in obs]
            return zeros,zeros
        with self.assertRaises(AssertionError):
            oracle.validate(never_reuse, n=2, max_depth=1, g=2)


class Counterexamples(unittest.TestCase):
    def test_coarse_drop_violates_upper_bound(self):
        original = ((0,0), (0,1,0), (0,0))
        truncated = ((0,0), (0,1), (0,0))
        obs = oracle.observe(original, 2)
        band = dict(oracle.by_lengths((2,3,2),2))[obs]
        self.assertEqual(sum(row[3] for row in band.high), 2)
        self.assertEqual(total(truncated,3), 3)
        self.assertNotEqual(oracle.observe(truncated,2), obs)

    def test_ratio_denominator_breaks_monotonicity(self):
        separate = ((0,0,0,0), (0,0,1,0))
        together = ((0,0,0,0), (0,0,0,1))
        self.assertEqual(oracle.observe(separate,2), oracle.observe(together,2))
        self.assertEqual(Fraction(total(separate,2), total(separate,8)), 1)
        self.assertEqual(Fraction(total(together,2), total(together,8)), Fraction(2,3))

    def test_endpoint_differences_do_not_bound_marginal_hits(self):
        traces = [((0,0),(1,0),(2,0)), ((0,0),(0,1),(0,2)), ((0,0),(1,0),(0,1))]
        self.assertEqual(len(set(oracle.observe(t,2) for t in traces)),1)
        self.assertEqual([(total(t,2),total(t,3)) for t in traces],[(0,0),(2,2),(0,1)])
        band = dict(oracle.by_lengths((2,2,2),2))[oracle.observe(traces[0],2)]
        self.assertEqual((band.low,band.high), (oracle.matrix(traces[0]),oracle.matrix(traces[1])))

    def test_nonzero_gain_at_both_extremes_can_disappear(self):
        inside = ((0,0,0,0),(0,1),(0,0,1,0))
        band = dict(oracle.by_lengths((4,2,4),2))[oracle.observe(inside,2)]
        self.assertEqual([total(t,4)-total(t,3)
                          for t in (band.low_witness,band.high_witness,inside)], [1,1,0])


if __name__ == "__main__":
    unittest.main()
