"""Regression cases for accidental reference replacement and coarsening collisions."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from prefixscope import Curve, observe, ranks
from tools import checkpoints as ch
from tools import evaluate as e

ROOT = Path(__file__).resolve().parents[1]


def native(depth):
    return observe([dict(input_length=512, hash_ids=[1]*32),
                    dict(input_length=512, hash_ids=[1]*depth+[2]*(32-depth))], 16)


class Binding(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.data, self.masked, self.frozen = (self.work / name for name in ("data","masked","frozen"))
        for folder in (self.data,self.masked,self.frozen,self.work/"reports"):
            folder.mkdir()
        self.source = self.data / "thinking.pst.gz"
        self.key = "thinking-512"
        native(1).export(self.source)
        e.mask(self.data,self.masked,"thinking")
        e.lock_predictions(self.masked,self.frozen,self.key)
        e.seal(self.frozen,[self.key])
        self.plan = ch.make_plans(self.masked,["thinking"])["thinking"]

    def measure(self):
        return ch.measure("thinking",self.plan,self.data,self.masked)

    def test_equal_coarse_observation_is_not_a_fine_identity(self):
        first, replacement = native(1),native(15)
        self.assertEqual(first.coarsen(512),replacement.coarsen(512))
        self.assertEqual([Curve.build(ranks(t)).at(8192) for t in (first,replacement)],[1,15])
        self.assertEqual(self.measure()["requests"],2)
        replacement.export(self.source)
        with self.assertRaisesRegex(ValueError,"input mismatch"):
            self.measure()

    def test_supplement_verifies_the_frozen_sidecar(self):
        e.save(self.frozen/(self.key+".bind"),{})
        with self.assertRaisesRegex(ValueError,"changed binding"):
            self.measure()

    def test_prevent_self_comparison_before_writing(self):
        for script, report in (("evaluate","results"),("checkpoints","checkpoints")):
            target = self.work/"reports"/(report+".json")
            e.save(target, {"test":9999})
            result = subprocess.run([sys.executable,"-B",str(ROOT/"tools"/(script+".py")),
                "--work",str(self.work),"--data",str(self.data),"--compare",str(target)],
                text=True,capture_output=True)
            self.assertEqual(result.returncode,2,result.stderr)
            self.assertIn("keep reference reports outside",result.stderr)
            self.assertEqual(e.read(target),{"test":9999})

    def test_protect_bundled_reports_even_without_compare(self):
        with self.assertRaisesRegex(ValueError, "project root"):
            e.separate_outputs(ROOT, None)
        e.separate_outputs(self.work, ROOT/"reports"/"results.json")
