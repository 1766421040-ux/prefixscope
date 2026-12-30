"""Optional CPU-only differential replay of the pinned vLLM pool metadata.

The public release stores per-request hit counts. The report can be regenerated
from those counts or from the reference implementation. Neither uses weights.
"""
from __future__ import annotations
import argparse
import json
from hashlib import sha256
import gzip
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prefixscope import Tape, hit_pages, ranks
from prefixscope.physical import identities as stream, replay as native_replay
from prefixscope.pool import slot_ranks
from tools.evaluate import BAILIAN, GOALS, encode, fingerprint, read, sha

PAGE = 16
CAPS = (8192, 16384)
MODES = ("ideal", "reserve", "lo16", "hi16", "lo512", "hi512")
REPORT = ROOT / "reports/pool.json"
COUNTS = ROOT / "reports/pool-counts.json.gz"


def baseline(tape, coarse, key):
    if key in ("ideal","reserve"):
        return ranks(tape, reserve_last=(key=="reserve"))
    return slot_ranks(tape if key.endswith("16") else coarse, PAGE, lower=key.startswith("lo"))


def difference(reference, values):
    delta = [a-b for a,b in zip(values,reference)]
    return dict(over=sum(x>0 for x in delta), under=sum(x<0 for x in delta),
                first_row=next((i+1 for i,x in enumerate(delta) if x),None),
                max_abs_pages=max(map(abs,delta)))


def summarize(tape, cap, truth, values):
    if len(truth)!=len(tape.rows) or any(len(v)!=len(truth) for v in values.values()):
        raise ValueError("wrong request count")
    for r in tape.rows:
        i = r.order
        observed = truth[i]
        if type(observed) is not int or not 0 <= observed <= (r.tokens-1)//PAGE:
            raise ValueError("invalid hit count")
        q = [values["lo512"][i], values["lo16"][i], observed,
             values["hi16"][i], values["hi512"][i]]
        if q != sorted(q):
            raise AssertionError(f"physical range missed at request {i+1} and {cap} slots: {q}")
    totals = {"physical":sum(truth)*PAGE, **{k:sum(v)*PAGE for k,v in values.items()}}
    goals = {}
    for block in ("16","512"):
        low,high = [totals[s+block] for s in ("lo","hi")]
        goals[block] = ["yes" if low*100 >= g*tape.tokens else "no" if high*100 < g*tape.tokens
                        else "open" for g in GOALS]
    return dict(slots=cap, requests=len(truth), tokens=tape.tokens,
                aligned=sum(r.tokens%PAGE==0 for r in tape.rows),
                hit_tokens=totals,
                comparison={k:difference(truth,v) for k,v in values.items()}, decisions=goals)


def toy():
    return [(4,(1,2)), (2,(1,)), (2,(1,)), (2,(1,)), (5,(1,2))]


def compute(rerun, out, repeat_only):
    if sys.version_info < (3,10):
        raise SystemExit("Use Python 3.10+")
    lock = ROOT/"experiments/pool-protocol.sha256"
    protocol = sha(ROOT/"experiments/pool-protocol.md")
    if lock.read_text().split()[0] != protocol:
        raise ValueError("protocol changed")
    if rerun:
        from compat.vllm092 import replay
    archive = {} if out else json.loads(gzip.decompress(COUNTS.read_bytes()))
    result = dict(schema="prefixscope/physical-v1", version="v0.9.2", goals=GOALS,
                  protocol=protocol, page=PAGE, rows={})
    if rerun:
        d = replay(iter(toy()), 3, page=2)
        if d != [0,0,0,0,1]:
            raise ValueError(f"unexpected duplicate-page result {d}")
    for name in BAILIAN:
        tape = Tape.load(ROOT/"data"/(name+".pst.gz"))
        if tape.block!=PAGE or any(not 0<r.tokens<=PAGE*min(CAPS) for r in tape.rows):
            raise ValueError("ineligible tape")
        coarse = tape.coarsen(512)
        identity = fingerprint(tape)
        if out:
            archive[name] = {"source": identity}
        if archive[name]["source"] != identity:
            raise ValueError("changed tape")
        if not repeat_only:
            estimates = {cap:{} for cap in CAPS}
            for key in MODES:
                segments = list(baseline(tape, coarse, key))
                for cap in CAPS:
                    estimates[cap][key] = [hit_pages(row,cap) for row in segments]
                del segments
        for cap in CAPS:
            if rerun:
                counts = replay(stream(tape),cap,page=PAGE)
                if out:
                    archive[name][str(cap)] = counts
                elif archive[name][str(cap)] != counts:
                    raise ValueError(f"physical replay changed: {name} {cap}")
            truth = archive[name][str(cap)]
            if not repeat_only:
                if list(native_replay(tape,PAGE,cap)) != truth:
                    raise ValueError(f"independent physical replay differs: {name} {cap}")
                result["rows"][name+"-"+str(cap)] = summarize(tape,cap,truth,estimates[cap])
            print(name,cap,len(truth),"requests,",sum(truth),"page hits",flush=True)
    if set(archive)!=set(BAILIAN) or any(set(row)!={"source",*map(str,CAPS)} for row in archive.values()):
        raise ValueError("incorrect archive keys")
    content = encode(archive).encode()
    result["counts_sha256"] = sha256(content).hexdigest()
    if out:
        out.mkdir(parents=True,exist_ok=False)
        (out/COUNTS.name).write_bytes(gzip.compress(content,mtime=0))
        (out/REPORT.name).write_text(encode(result)+"\n",encoding="utf-8")
    else:
        saved = read(REPORT)
        if result["counts_sha256"] != saved["counts_sha256"] or (not repeat_only and saved!=result):
            raise ValueError("different physical report")
    print("Matched the reference." if not out else "Created the independent report.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument("--out",type=Path,help="write both rerun artifacts to a new directory")
    flags.add_argument("--reference",action="store_true",help="also rerun the vLLM metadata path")
    flags.add_argument("--reference-only",action="store_true",help="only compare physical counts")
    args=parser.parse_args()
    compute(bool(args.out or args.reference or args.reference_only),args.out,args.reference_only)
