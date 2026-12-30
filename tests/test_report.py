import json
from pathlib import Path
import subprocess
import sys
import unittest

from tools.report import arrays, check, read, statistics
from tools.evaluate import encode

ROOT = Path(__file__).resolve().parents[1]


def command(*args, expected=0):
    res = subprocess.run([sys.executable, "-B", "-m", "prefixscope", *args],
                         cwd=ROOT, text=True, capture_output=True)
    if res.returncode != expected:
        raise AssertionError(res.stderr)
    return res.stderr if expected else json.loads(res.stdout)


class EndToEnd(unittest.TestCase):
    def test_three_commands_and_reserve(self):
        base = ["examples/marked.jsonl","--block","5","--page","1"]
        request = [*base, "--goal", "33/100","--capacity","34"]
        a = command("audit",*request)
        self.assertEqual(a["decision"]["hits_pages"],[10,19])
        self.assertEqual(a["decision"]["status"],"undetermined")
        pick = command("recommend",*base)
        self.assertEqual(pick["checkpoint_tokens"],7)
        self.assertEqual(pick["guaranteed_reduction_tokens"],3)
        after = command("refine",*request,"--at-token","7","--curves")
        self.assertEqual(after["decision"]["hits_pages"],[12,18])
        self.assertEqual(after["decision"]["status"],"guaranteed")
        self.assertEqual(after["curves"]["high"][-1][1],18)
        held = command("refine",*request,"--at-token","7","--reserve-last")
        self.assertLessEqual(held["decision"]["hits_pages"][1],18)
        self.assertTrue(held["reserve_last"])

    def test_invalid_checkpoint(self):
        for at in ("0","5","10","-1"):
            command("refine","examples/marked.jsonl","--block","5","--page","1",
                    "--at-token",at,"--goal","0.5","--capacity","1",expected=2)
        command("refine","data/thinking.pst.gz","--at-token","2","--capacity","1",
                "--goal","0.1",expected=2)

    def test_large_curve_reader(self):
        pairs = {"u":{"high":[[0,0,1],[2,2,0]],"low":[[0,0,0]]},
                 "v":{"low":[[0,0,1],[3,3,0]]}}
        self.assertEqual(list(arrays(encode(pairs))),
                         [(k,m,v) for k,node in pairs.items() for m,v in node.items()])

    def test_saved_data_and_disputed_example(self):
        r=ROOT/"reports"
        report=read(r/"results.json")
        series=read(r/"series.json")
        extra=read(r/"checkpoints.json")
        check(report, series, extra)
        self.assertEqual(statistics(report),read(r/"summary.json"))
        example=series["by_key"]["traceB-512"]
        self.assertEqual([example[key]["first"][39] for key in ("high","native","low")],
                         [30,14754,None])
        choice=extra["plans"]["traceB"]["action"]
        self.assertEqual(choice["checkpoint_tokens"],176)
        self.assertEqual(extra["measurements"]["traceB"]["totals"]["q11"]["decided"],32)
        example["native"]["sample"][0] += 1
        with self.assertRaises(ValueError):
            check(report,series,extra)
