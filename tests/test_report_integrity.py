"""Corrupt one field in memory and check that the offline report rejects it."""
from pathlib import Path
import unittest

from tools.report import check, read


REPORTS = Path(__file__).resolve().parents[1] / "reports"


class ReportIntegrity(unittest.TestCase):
    def setUp(self):
        self.report = read(REPORTS / "results.json")
        self.series = read(REPORTS / "series.json")
        self.extra = read(REPORTS / "checkpoints.json")
        self.row = next(r for r in self.report["rows"] if r["key"] == "traceB-512")
        self.curves = self.series["by_key"]["traceB-512"]
        self.totals = self.extra["measurements"]["traceB"]["totals"]

    def rejects(self, obj, key, value, reason):
        original = obj[key]
        try:
            obj[key] = value
            with self.assertRaisesRegex(ValueError, reason):
                check(self.report, self.series, self.extra)
        finally:
            obj[key] = original

    def test_grid_coverage_and_order(self):
        table = self.row["table"]
        self.rejects(self.row, "table", table[:-1], "capacity table")
        self.rejects(self.row, "table", table[::-1], "capacity table")
        rows = self.report["rows"]
        self.rejects(self.report, "rows", rows + [rows[0]], "unexpected datasets")

    def test_inverses_cover_all_targets_and_agree_with_infinity(self):
        for method in ("low", "native", "high"):
            curve = self.curves[method]
            self.rejects(curve, "first", [], "100 inverse targets")
            self.rejects(curve, "first", curve["first"][:-1], "100 inverse targets")
        self.rejects(self.curves["high"]["first"], 39, None, "reachability")
        self.rejects(self.curves["low"]["first"], 99, 10**7, "reachability")

    def test_recompute_classification_errors_and_rank_counts(self):
        stats = self.row["stats"]
        for key in ("mid_fp", "unknown", "rank_comparisons", "requests"):
            with self.subTest(key=key):
                self.rejects(stats, key, stats[key]+1, "grid statistics")

    def test_gain_uses_one_reference_path_at_both_capacities(self):
        self.rejects(self.row, "gain_native_tokens", self.row["gain_native_tokens"]+16,
                     "native gain")
        self.rejects(self.row, "gain_outer_tokens", [0,0], "gain bounds")

    def test_supplement_bounds_and_cost(self):
        item = self.totals["q11"]
        action = self.extra["plans"]["traceB"]["action"]
        for count in (-1, self.totals["baseline"]["decided"]-1, 49):
            self.rejects(item, "decided", count, "supplementary totals")
        for width in (-1, action["worst_remaining_width_tokens"]+16):
            self.rejects(item, "infinity_width_tokens", width, "supplementary totals")
        self.rejects(item, "hit_tokens_8192", [0,0], "supplementary totals")
        self.rejects(item, "extra_ids", item["extra_ids"]+1, "marker count")
        self.rejects(action, "finite_capacity_optimality", True, "checkpoint guarantee")

    def test_both_log_resolutions_match_main_replay(self):
        for method in ("baseline", "uniform256"):
            row = self.totals[method]
            self.rejects(row, "infinity_width_tokens", row["infinity_width_tokens"]-16,
                         "primary replay")
