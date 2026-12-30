import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from prefixscope import Tape, Row, dominates, ranks, envelope, observe, read_trace, required_hits


def req(n, ids, t=None):
    return {"input_length":n, "hash_ids":ids, **({} if t is None else {"timestamp":t})}


class TraceMethods(unittest.TestCase):
    def test_json_decimal_timestamp_precedes_file_order(self):
        rows = ['{"timestamp":1699999999,"input_length":16,"hash_ids":[1],"checkpoint_id":1}',
                '{"timestamp":1700000000.00000002,"input_length":16,"hash_ids":[2],"checkpoint_id":2}',
                '{"timestamp":1700000000.00000001,"input_length":16,"hash_ids":[1],"checkpoint_id":1}']
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clock.jsonl"
            path.write_text("\n".join(rows))
            for order, status in [("arrival","guaranteed"),("file","impossible")]:
                tape = read_trace(path, 16, order=order)
                self.assertEqual(envelope(tape,16).decision(1,"1/3")["status"],status)
                cmd = [sys.executable,"-B","-m","prefixscope","refine",str(path),
                       "--order",order,"--block","16","--page","8","--at-token","8",
                       "--capacity","2","--goal","1/3"]
                actual = json.loads(subprocess.check_output(cmd))
                self.assertEqual(actual["decision"]["status"],status)

    def test_denominator_is_all_inputs_and_age_is_stable(self):
        x = observe([req(19,[1,5]), req(17,[1,2]), req(14,[4])], 16)
        self.assertEqual(x.tokens,50)
        self.assertEqual(envelope(x,16).decision(1,"8/25")["status"],"guaranteed")
        self.assertEqual(envelope(x,16).decision(1,"0.3200000000001")["status"],"impossible")
        self.assertEqual(envelope(x,16).decision(0,0)["min_capacity_guaranteed"],0)
        self.assertIsNone(envelope(x,16).decision(1,1)["min_capacity_possible"])

    def test_bad_rows(self):
        for event in [req(32,[1]),req(16,[1,2]),req(3,[5,6]),req(16,[True]),req(16,[-1]),
                      req(16,[1<<64]),req(-1,[]),req(True,[]),req(1,[],float("nan")),
                      req(1,[0],"bad"),[], req(16,None),{}]:
            with self.subTest(event=event),self.assertRaises(ValueError):
                observe([event],16)
        with self.assertRaises(ValueError):
            observe([req(0,[],0),req(0,[])],16)
        with self.assertRaises(ValueError):
            observe([],1)
        with self.assertRaises(ValueError):
            envelope(observe([req(0,[])],1),1)

    def test_ties_and_arrival(self):
        rows = [req(16,[3],1),req(16,[4],1),req(16,[3],0)]
        x = observe(rows,16)
        y = observe(rows,16,order="reverse-ties")
        self.assertEqual(envelope(x,16).low.at(1),1)
        self.assertEqual(envelope(y,16).low.at(1),0)
        self.assertEqual(y,observe(rows,16,order="file"))

    def test_nested_labels_do_not_rejoin(self):
        x = observe([req(32,[1,2]),req(32,[0,2])],16)
        self.assertEqual(envelope(x,16).low.at(10),0)

    def test_invalid_tape_and_parameters(self):
        with self.assertRaises(ValueError):
            Tape(16,(Row(0,16,0),Row(0,16,1)))
        with self.assertRaises(ValueError):
            Tape(16,(Row(0,16,1),))
        with self.assertRaises(ValueError):
            Tape(16,(Row(0,32,0),Row(1,16,1)))
        x = observe([req(17,[1])],16)
        for meth,arg in [(x.coarsen,15),(x.coarsen,0),(x.coarsen,17)]:
            with self.assertRaises(ValueError):
                meth(arg)
        with self.assertRaises(ValueError):
            x.resolve(8,2)
        with self.assertRaises(ValueError):
            x.resolve(3,0)
        for goal in ("0/0","nan","1.1","-0.2","1/0"):
            with self.assertRaises(ValueError):
                required_hits(goal, 64, 16)

    def test_coarsening_congruent(self):
        x = observe([req(48,[1,2,3]),req(49,[1,2,6,7]),req(52,[1,2,3]),
                     req(61,[1,2,3]),req(67,[1,2,3,4]),req(67,[1,2,0,0])],16)
        self.assertEqual(x.coarsen(32).coarsen(64),x.coarsen(64))
        for share in range(4):
            w = x.coarsen(64).resolve(16,share)
            self.assertEqual(x.coarsen(64),w.coarsen(64))

    def test_reserve_does_not_change_writes(self):
        x = observe([req(16,[2]),req(16,[2]),req(17,[2])],16)
        self.assertEqual(list(ranks(x,reserve_last=True)),[(),(),((1,1),)])
        self.assertEqual(envelope(x,16,reserve_last=True).low.at(1),1)

    def test_dominance(self):
        self.assertTrue(dominates(((1,2),(4,5)),((1,1),(3,3),(5,6))))
        self.assertFalse(dominates(((1,1),(4,5)),((1,3),)))
        self.assertFalse(dominates(((1,1),),((3,4),)))

    def test_serialization_cli_witness(self):
        root = Path(__file__).resolve().parents[1]
        def cli(*args,code=0):
            res = subprocess.run([sys.executable,"-B","-m","prefixscope",*map(str,args)],
                                 cwd=root,text=True,capture_output=True)
            self.assertEqual(res.returncode,code,res.stderr)
            return json.loads(res.stdout) if not code else res.stderr
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            src="examples/ambiguous.jsonl"
            for ext in (".pst",".pst.gz"):
                path=p/("tiny"+ext)
                cli("mask",src,"--block",512,"--out",path)
                self.assertEqual(Tape.load(path),read_trace(root/src,512))
                cli("mask",src,"--block",512,"--out",path,code=2)
            result=cli("audit",path,"--capacity",16,"--goal","0.20","--expand-to",32)
            self.assertEqual(result["decision"]["status"],"undetermined")
            cli("witness",path,"--out",p/"pair")
            for j,b in enumerate(["low","high"]):
                f=p/"pair"/(b+".jsonl")
                x=read_trace(f,16)
                self.assertEqual(x.coarsen(512),Tape.load(path))
                self.assertEqual(envelope(x,16).low.at(16),result["decision"]["hits_pages"][j])
            cli("audit",path,"--capacity",-1,"--goal",0,code=2)
            cli("audit",src,"--capacity",0,"--goal",0,code=2)
            cli("witness",path,"--out",p/"pair",code=2)


if __name__=="__main__":
    unittest.main()
