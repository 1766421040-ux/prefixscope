"""Build the portable five-step physical counterexample from actual slot states."""
import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prefixscope import pool_bounds, read_trace
from prefixscope.physical import identities, replay
from compat.vllm092 import replay as reference

PAGE = ROOT/"reports/physical.html"


def scenario(first, capacity):
    tape = read_trace(ROOT/"examples"/(first.lower()+".jsonl"),1)
    words = [first,"PSZ","PTB","PTBX","PSZX"]
    mapping = {}
    for (n,ids), word in zip(identities(tape),words):
        if n != len(word):
            raise ValueError("wrong length")
        for d,key in enumerate(ids,1):
            if mapping.setdefault(key,word[:d])!=word[:d]:
                raise ValueError("inconsistent prefix")
    if len(set(mapping.values()))!=len(mapping):
        raise ValueError("one prefix has different identifiers")
    upstream=reference(identities(tape),capacity,1)
    states=[]
    previous={}
    for step,(hits,slots) in enumerate(replay(tape,1,capacity,trace=True)):
        if upstream[step]!=hits:
            raise ValueError("slot replay disagrees with upstream")
        row=[dict(id=uid,key=mapping[key],mode=("hit" if i<hits else "new")
                  if i<len(words[step]) else "old") for i,(uid,key) in enumerate(slots)]
        removed=[dict(id=uid,key=k) for uid,k in previous.items() if uid not in dict(slots)]
        previous={x["id"]:x["key"] for x in row}
        states.append(dict(word=words[step], hits=hits, row=row, removed=removed,
                           total=sum(upstream[:step+1])))
    return tape.coarsen(2),states


def payload():
    report=json.loads((ROOT/"reports/pool.json").read_text())
    raw=gzip.decompress((ROOT/"reports/pool-counts.json.gz").read_bytes())
    if report["counts_sha256"]!=sha256(raw).hexdigest():
        raise ValueError("physical count archive changed")
    archive=json.loads(raw)
    for key,row in report["rows"].items():
        name,c=key.split("-")
        if len(archive[name][c])!=row["requests"] or sum(archive[name][c])*16!=row["hit_tokens"]["physical"]:
            raise ValueError("physical aggregate mismatch")
    variants={}
    for c in range(4,10):
        one,a=scenario("PTA",c)
        two,b=scenario("PTB",c)
        late=reference(identities(one.resolve(1,1)),c,1)
        if one!=two or late!=[r["hits"] for r in b]:
            raise ValueError("bad coarse observation")
        decision=pool_bounds(one,1).decision(c,"1/2")
        variants[c]=dict(a=a,b=b,range=decision["hits_pages"])
    if [variants[6][k][-1]["total"] for k in ("a","b")] != [9,8]:
        raise ValueError("counterexample disappeared")
    return dict(stats=report["rows"], variants=variants)


def main():
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--out",type=Path)
    args=p.parse_args()
    template=Path(__file__).with_name("pool.html").read_text(encoding="utf-8")
    encoded=json.dumps(payload(),ensure_ascii=False,separators=(",",":"),sort_keys=True)
    result=template.replace("@@DATA@@",encoded.replace("<","\\u003c")).encode()
    if args.check:
        if PAGE.read_bytes()!=result:
            raise SystemExit("physical.html differs")
        print("Verified all 60 slot states and the 8 empirical views.")
    else:
        with args.out.open("xb") as file:
            file.write(result)


if __name__=="__main__":
    main()
