"""Supplementary telemetry study. Use a completed tools/evaluate.py directory."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prefixscope import Tape, Curve, ranks, dominates
from prefixscope.checkpoint import profile, recommend, simulate
from tools.evaluate import (BAILIAN, CAPS, GOALS, PAGE, check_binding, fingerprint,
                            read, save, separate_outputs)

SOURCES = BAILIAN + ["conversation", "toolagent"]
BLOCK = 512
FIXED = [1, 16, 31]


def make_plans(masked: Path, names):
    # Only masked data are available to the scheduling rule.
    plans = {}
    for name in names:
        coarse = Tape.load(masked/(name+"-512.pst.gz"))
        if coarse.block != BLOCK:
            raise ValueError("expected 512-token input log")
        p = profile(coarse, PAGE)
        summary = recommend(coarse, PAGE)
        q = p.choose()[0]
        candidates = set(FIXED)
        if q is not None:
            candidates.add(q)
        guarantees = {str(k):p.reduction(k)*PAGE for k in sorted(candidates)}
        plans[name] = dict(action=summary, guarantees=guarantees,
                           observation_sha256=fingerprint(coarse))
    return plans


def describe(lower, higher, fine_ranks, coarse, price, minimum, original):
    if lower.coarsen(BLOCK) != coarse or higher.coarsen(BLOCK) != coarse:
        raise AssertionError("supplement cannot change known observations")
    lo, hi = list(ranks(lower)), list(ranks(higher))
    if len(lo) != len(hi) or len(lo) != len(fine_ranks):
        raise ValueError("row count mismatch")
    for i,(a,t,b) in enumerate(zip(lo,fine_ranks,hi)):
        if not dominates(t, a) or not dominates(b,t):
            raise AssertionError(f"native row {i} outside refined interval")
    left, right = Curve.build(lo), Curve.build(hi)
    width = (right.counts[-1]-left.counts[-1])*PAGE
    if minimum is not None and not 0 <= width <= original-minimum:
        raise AssertionError("minimax guarantee violated")
    decided = 0
    n = coarse.tokens
    for c in CAPS:
        lo_c, hi_c = left.at(c)*PAGE, right.at(c)*PAGE
        decided += sum(lo_c*100 >= t*n or hi_c*100 < t*n for t in GOALS)
    return dict(extra_ids=price, infinity_width_tokens=width,
                hit_tokens_8192=[left.at(8192)*PAGE, right.at(8192)*PAGE], decided=decided)


def measure(name, plan, data, masked):
    coarse = Tape.load(masked/(name+"-512.pst.gz"))
    if fingerprint(coarse) != plan["observation_sha256"]:
        raise ValueError("the coarse tape changed")
    fine = Tape.load(data/(name+".pst.gz"))
    if fine.block != PAGE or fine.coarsen(BLOCK) != coarse:
        raise ValueError("mismatched fine reference")
    check_binding(masked.parent / "frozen", f"{name}-{BLOCK}",
                  fingerprint(fine), fingerprint(coarse))
    native = list(ranks(fine))
    original = plan["action"]["original_width_tokens"]

    def report(lo,hi,price,minimum):
        return describe(lo,hi,native,coarse,price,minimum,original)

    out = {"baseline":report(coarse.resolve(PAGE,0),coarse.resolve(PAGE,31),0,0)}
    if out["baseline"]["infinity_width_tokens"] != original:
        raise AssertionError("direct width and structural width disagree")
    for key, minimum in plan["guarantees"].items():
        q = int(key)
        lo, hi = simulate(fine,BLOCK,q)
        price = sum(r.tokens >= q*PAGE for r in coarse.rows)
        out["q"+str(q)] = report(lo,hi,price,minimum)
    half = fine.coarsen(256)
    count = sum(r.tokens//256 - r.tokens//512 for r in coarse.rows)
    out["uniform256"] = report(half.resolve(PAGE,0),half.resolve(PAGE,15),count,None)
    return dict(totals=out, input_tokens=fine.tokens, requests=len(fine.rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT/"data")
    p.add_argument("--stage", choices=["all","design","measure"], default="all")
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    try:
        separate_outputs(args.work, args.compare)
    except ValueError as error:
        p.error(str(error))
    masked = args.work/"masked"
    dest = args.work/"reports"
    dest.mkdir(parents=True,exist_ok=True)
    design = dest/"checkpoint-plans.json"
    if args.stage in ("all","design"):
        plans = make_plans(masked,SOURCES)
        save(design,plans)
        for key,info in plans.items():
            print(key,info["action"],flush=True)
    if args.stage in ("all","measure"):
        plans = read(design)
        if plans != make_plans(masked,SOURCES):
            raise ValueError("checkpoint plan cannot be reproduced from observations")
        locked = args.work / "frozen"
        if args.compare:
            known = args.compare.with_name("bindings.json")
            if known.exists() and read(known) != read(locked / "bindings.json"):
                raise ValueError("the main input bindings changed")
        for name in SOURCES[len(BAILIAN):]:
            # These public logs are native 512-token observations.
            observation = plans[name]["observation_sha256"]
            check_binding(locked, f"{name}-{BLOCK}", observation, observation)
        report = dict(schema="checkpoint/1", page=PAGE, block=BLOCK, plans=plans, measurements={})
        for name in BAILIAN:
            report["measurements"][name]=measure(name,plans[name],args.data,masked)
            print("checked",name,flush=True)
        save(dest/"checkpoints.json",report)
        if args.compare and read(args.compare) != report:
            raise AssertionError("different supplementary results")


if __name__ == "__main__":
    main()
