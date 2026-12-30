"""Command line interface for prefix-cache trace auditing."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

from . import Tape, envelope, expansion, read_trace
from .trace import integer, read_events
from .checkpoint import answered, recommend, refined_envelope
from .pool import pool_bounds
from .physical import exact


def load(args) -> Tape:
    if args.file.name.endswith((".pst", ".pst.gz")):
        if args.block is not None or args.order != "arrival":
            raise ValueError("tape already fixes order and block. Omit --block and --order")
        src = Tape.load(args.file)
    else:
        if not args.block:
            raise ValueError("JSONL needs --block in tokens")
        src = read_trace(args.file, args.block, order=args.order)
    return src.coarsen(args.coarsen) if args.coarsen is not None else src


def _write(rows, path):
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=f)


def analyze(args):
    if args.command == "refine":
        if args.file.name.endswith((".pst", ".pst.gz")) or not args.block:
            raise ValueError("refine requires raw JSONL and --block")
        integer(args.page, "page", 1)
        if args.at_token % args.page:
            raise ValueError("checkpoint must be on a fine-page boundary")
        opener = gzip.open if args.file.suffix == ".gz" else open
        with opener(args.file, "rt", encoding="utf-8") as stream:
            forms = answered(read_events(stream),
                             args.block, args.page, args.at_token // args.page, order=args.order)
        bounds = refined_envelope(*forms, reserve_last=args.reserve_last)
        return report(args, bounds, len(forms[0].rows), args.block,
                      checkpoint_tokens=args.at_token)
    tape = load(args)
    if args.command == "pool":
        if args.exact:
            return exact(tape, args.page, args.capacity, args.goal)
        bounds = pool_bounds(tape, args.page)
        return {"model": "serial full-attention prefill pool; usable slots exclude null block",
                "sharp": False, "requests": len(tape.rows), "input_tokens": tape.tokens,
                "log_block": tape.block, "page": args.page,
                "decision": bounds.decision(args.capacity, args.goal)}
    if args.command == "recommend":
        return recommend(tape, args.page)
    if args.command == "mask":
        if args.out.exists():
            raise FileExistsError(args.out)
        if not args.out.name.endswith((".pst", ".pst.gz")):
            raise ValueError("use .pst or .pst.gz for a compact observation")
        tape.export(args.out)
        return {"file": str(args.out), "block": tape.block, "requests": len(tape.rows)}
    if args.command == "witness":
        integer(args.page, "page", 1)
        lo = tape.resolve(args.page, 0)
        hi = tape.resolve(args.page, tape.block//args.page-1)
        args.out.mkdir(parents=True, exist_ok=False)
        for side, fine in [("low",lo),("high",hi)]:
            _write(fine.symbols(), args.out / (side + ".jsonl"))
        return {"witnesses": ["low.jsonl", "high.jsonl"], "directory": str(args.out),
                "page": args.page, "namespace": "independent, artificial symbols"}
    bounds = envelope(tape, args.page, reserve_last=args.reserve_last)
    info = report(args, bounds, len(tape.rows), tape.block)
    if args.expand_to is not None:
        info["expansion"] = expansion(tape, args.page, args.capacity, args.expand_to,
                                     reserve_last=args.reserve_last)
    return info


def report(args, bounds, count, block, **metadata):
    result = {
        **metadata,
        "model": "serial prefix LRU; read before update; MRU shallow first; prompts only",
        "requests": count, "input_tokens": bounds.tokens, "log_block": block,
        "page": args.page, "reserve_last": args.reserve_last,
        "decision": bounds.decision(args.capacity, args.goal),
    }
    if args.curves:
        result["curve_units"] = ["capacity_pages", "total_page_hits", "slope_to_next_knot"]
        result["curves"] = {"low": bounds.low.to_rows(), "high": bounds.high.to_rows()}
    return result


def main():
    parser = argparse.ArgumentParser(prog="prefixscope",
                                     description="Bound prompt reuse from coarse anonymous logs.")
    actions = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "audit": "decide an input reuse target from a coarse log",
        "pool": "bound serial full-attention prefill with physical slots (conservative)",
        "mask": "remove fine identities and save a compact observation",
        "witness": "export compatible low and high symbolic logs",
        "recommend": "choose one extra checkpoint for unlimited capacity",
        "refine": "audit a JSONL log with an extra checkpoint_id",
    }
    for command, description in descriptions.items():
        p = actions.add_parser(command, help=description)
        p.add_argument("file", type=Path, help="JSONL (also .gz) or .pst[.gz]")
        p.add_argument("--block", type=int, help="source logging width in tokens (JSONL only)")
        if command != "refine":
            p.add_argument("--coarsen", type=int, help="hide input at a multiple of source width")
        else:
            p.add_argument("--at-token", type=int, required=True, help="extra prefix length, tokens")
        p.add_argument("--order", choices=("arrival", "reverse-ties", "file"), default="arrival")
        if command != "mask":
            p.add_argument("--page", type=int, default=16, help="engine page width in tokens")
        if command == "pool":
            p.add_argument("--capacity", type=int, required=True, help="usable physical slots, excluding null")
            p.add_argument("--exact", action="store_true", help="replay the physical queue at full page resolution")
            p.add_argument("--goal", required=True, help="target input fraction")
        elif command in ("audit", "refine"):
            p.add_argument("--capacity", type=int, required=True, help="inter-request pages")
            p.add_argument("--goal", required=True, help="target input fraction, e.g. 0.3 or 3/10")
            if command == "audit":
                p.add_argument("--expand-to", type=int, help="bound extra hits at a larger page budget")
            p.add_argument("--reserve-last", action="store_true",
                           help="recompute last page on aligned lookups, still store it")
            p.add_argument("--curves", action="store_true", help="include all-capacity curve knots")
        elif command in ("mask", "witness"):
            p.add_argument("--out", type=Path, required=True,
                           help="new tape file (mask) or new directory (witness)")
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args), indent=2, ensure_ascii=False))
    except (OSError, ValueError, OverflowError, EOFError) as e:
        print(f"prefixscope: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
